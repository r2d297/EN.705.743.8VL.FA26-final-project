"""Quantized drop-in replacements for the three weight-carrying modules of our GPT.

    CustomLinear    -> QuantizedLinear      (MLP layers fc1 / fc2 and the output head)
    CustomEmbedding -> QuantizedEmbedding   (token and position tables)
    CustomMHA       -> QuantizedMHA         (attention weights W_qkv and W_o)

Each one keeps its weight matrix in a QuantizedWeight, which holds the low-precision storage
(INT8 codes or packed INT4 codes with FP32 scales, or FP16 values) and converts it back to
FP32 inside forward. All arithmetic and all activations stay in FP32, so compared with the
FP32 model the ONLY thing that changes is the rounding error in the weights. Biases and
LayerNorm parameters are left in FP32.

Why only the weight matrices are quantized:
  * Activations. Keeping them in FP32 isolates the effect under study: every difference
    between a quantized model and its FP32 original (perplexity, top-1 agreement, KL) comes
    from w_hat - w. Integer activations would also need activation ranges measured on data,
    while weight ranges are read off the weights themselves.
  * Biases. A bias is a vector with one value per output channel, next to a matrix with
    input_size values per output channel, so quantizing it would save almost no storage.
  * LayerNorm. Its gain and shift are two vectors of d_model values; convert.quantize_model()
    never replaces these modules, so they keep their FP32 parameters.

What this design does and does not give. A quantized model stores less: its state_dict
contains the low-precision buffers instead of FP32 matrices, which is what
convert.storage_report() counts. It does not compute less: every forward pass first rebuilds
the FP32 values (code * scale; for an embedding only the rows that are looked up) and then
runs the same FP32 arithmetic as before.

How the classes are used: convert.quantize_model() copies a trained GPTModel and swaps these
modules in for the selected components (experiments E1-E5). quant/hf_gpt2.py uses
QuantizedWeight directly for the protected-column variant on GPT-2 (E6).
"""

from dataclasses import dataclass

import torch

from gpt.mha import CustomMHA

from . import quantizer


@dataclass(frozen=True)
class QuantSpec:
    """How to store a weight matrix.

    precision   : "fp32" (leave untouched), "fp16", "int8" or "int4"
    granularity : "per_tensor", "per_channel" or "group"   (ignored for fp32 / fp16)
    group_size  : weights per scale when granularity == "group" (ignored otherwise)

    A spec compares by its three fields, which experiments.py relies on
    (`spec in PRECISION_SWEEP`), and the dataclass is frozen, so one spec object can safely be
    shared by every layer of a model. ValueError is raised as soon as a spec is created,
    before any model is touched, for an unknown precision and, for the integer precisions,
    for an unknown granularity or granularity "group" without a group_size of at least 1.
    """
    precision: str = "int8"
    granularity: str = "per_channel"
    group_size: int | None = None

    def __post_init__(self):
        """Validate the fields (called automatically by the generated __init__)."""
        if self.precision not in ("fp32", "fp16", "int8", "int4"):
            raise ValueError(f"unknown precision {self.precision!r}")
        # fp32 and fp16 store plain floating-point values without scales, so the granularity
        # fields have no meaning for them and are not checked
        if self.is_integer:
            if self.granularity not in quantizer.GRANULARITIES:
                raise ValueError(f"unknown granularity {self.granularity!r}")
            # None, 0 and negative sizes are all rejected
            if self.granularity == "group" and (self.group_size is None or self.group_size < 1):
                raise ValueError("granularity='group' needs a group_size of at least 1")

    @property
    def is_integer(self):
        """True for the formats that store integer codes and scales (int8, int4)."""
        return self.precision in ("int8", "int4")

    @property
    def bits(self):
        """Bits per stored weight value, not counting scales: 32, 16, 8 or 4.

        For the integer formats this is the bit width passed to the quantizer, where it
        selects qmax (127 or 7).
        """
        return {"fp32": 32, "fp16": 16, "int8": 8, "int4": 4}[self.precision]

    @property
    def label(self):
        """Short human-readable name used in tables and plots, e.g. 'INT4 group-32'.

        experiments.py also writes it to the `config` column of the result rows. The
        floating-point formats have no granularity, so their label is just 'FP32' or 'FP16'.
        """
        if not self.is_integer:
            return self.precision.upper()
        gran = {"per_tensor": "per-tensor", "per_channel": "per-channel",
                "group": f"group-{self.group_size}"}[self.granularity]
        return f"{self.precision.upper()} {gran}"


class QuantizedWeight(torch.nn.Module):
    """One 2-D weight matrix held in reduced precision.

    Buffers (all of them are part of the state_dict, so they are what a saved model contains):
        data              float16 (rows, cols)             FP16 only
        codes             int8  (rows, cols)               INT8
                          uint8 (rows, ceil(cols/2))       INT4, two codes per byte
        scales            float32, see quantizer.compute_scales     INT8 and INT4
        protected_idx     int32 (k,)                       optional, experiment E4
        protected_values  float16 (rows, k)                optional, experiment E4

    The tensors are registered as buffers, not Parameters: they follow the module to another
    device and are saved with it, but nothing is trained after quantization. Their names
    matter, because convert.storage_report() sorts the bytes of a model into codes, scales
    and protected storage by these names.

    "Protected" columns are input channels whose weights are kept in FP16 instead of being
    quantized (the outlier-aware variant). dequantize() writes them back over the dequantized
    matrix, so those columns carry FP16 rounding error only. The codes still cover all `cols`
    columns, with code 0 in the protected ones, so the FP16 copy and the index list are
    stored in addition to the codes.

    The original FP32 matrix is not kept. dequantize() rebuilds an FP32 approximation on
    every call and returns it as a temporary tensor; nothing caches it.
    """

    def __init__(self, weight, spec, protected_cols=None):
        """
        param weight         : (rows, cols) FP32 matrix, one row per output channel (or per
                               token / position for an embedding table). Not modified.
        param spec           : a QuantSpec with precision "fp16", "int8" or "int4". "fp32"
                               raises ValueError: such a matrix needs no wrapper.
        param protected_cols : optional sequence or 1-D tensor of column indices to keep in
                               FP16. None or empty means none. Integer precisions only: a
                               non-empty selection with an "fp16" spec raises ValueError.
        """
        super().__init__()
        if spec.precision == "fp32":
            raise ValueError("fp32 weights are not wrapped in a QuantizedWeight")
        weight = weight.detach().to(torch.float32)
        # spec, rows and cols are plain attributes, not part of the state_dict. They are
        # needed to decode the buffers, e.g. cols to unpack an INT4 row of ceil(cols / 2) bytes.
        self.spec = spec
        self.rows, self.cols = weight.shape
        has_protected = protected_cols is not None and len(protected_cols) > 0

        if spec.precision == "fp16":
            # FP16 needs no scales or codes: the values are simply cast to half precision.
            # Protecting columns in FP16 would change nothing, so asking for it is an error.
            if has_protected:
                raise ValueError("protected columns only make sense for integer precisions")
            self.register_buffer("data", weight.to(torch.float16))
            return

        idx = None
        if has_protected:
            idx = torch.as_tensor(protected_cols, dtype=torch.long, device=weight.device)
        # codes: int8 (rows, cols); scales: float32 (1, 1), (rows, 1) or (rows, n_groups).
        # The protected columns are excluded from every absmax and receive code 0.
        codes, scales = quantizer.quantize(
            weight, spec.bits, spec.granularity, spec.group_size, exclude_cols=idx)
        if spec.bits == 4:
            # int8 (rows, cols) -> uint8 (rows, ceil(cols / 2)): without packing, a 4-bit
            # code would still occupy a whole byte and INT4 would be no smaller than INT8
            codes = quantizer.pack_int4(codes)
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        if has_protected:
            # The indices are stored as int32 (4 bytes each) and converted back to long when
            # used for indexing. The values are taken from the original FP32 weight:
            # (rows, cols) -> (rows, k), then cast to FP16.
            self.register_buffer("protected_idx", idx.to(torch.int32))
            self.register_buffer("protected_values", weight[:, idx].to(torch.float16))

    @property
    def has_protected(self):
        """True if this matrix keeps some columns in FP16 (the buffers exist only then)."""
        return hasattr(self, "protected_idx")

    def dequantize(self, rows=None):
        """Return the weight as FP32.

        param rows : optional long tensor of row indices of any shape. If given, only those
                     rows are converted and the result has shape rows.shape + (cols,). This
                     is what an embedding lookup needs: it never touches the rest of the table.

        returns a new float32 tensor, of shape (self.rows, self.cols) when `rows` is None.
        For the integer formats it is code * scale with the protected columns (if any)
        overwritten by their FP16 values; for FP16 it is the stored values cast to float32.

        Raises NotImplementedError for a row lookup on a matrix with protected columns. The
        combination does not occur: embedding tables are never given protected columns.
        """
        if self.spec.precision == "fp16":
            data = self.data if rows is None else self.data[rows]
            return data.to(torch.float32)

        # Indexing with `rows` gathers along the first dimension:
        # (self.rows, width) -> rows.shape + (width,), where width is cols or ceil(cols / 2).
        codes = self.codes if rows is None else self.codes[rows]
        scales = self.scales
        # Each gathered row needs its own scale(s): (self.rows, 1) -> rows.shape + (1,) or
        # (self.rows, n_groups) -> rows.shape + (n_groups,). A scale tensor with a single row
        # (per-tensor, or a one-row matrix) is shared and broadcasts as it is.
        if rows is not None and scales.shape[0] > 1:
            scales = scales[rows]
        if self.spec.bits == 4:
            # unpack after gathering, so only the rows that were looked up are expanded:
            # uint8 (..., ceil(cols / 2)) -> int8 (..., cols)
            codes = quantizer.unpack_int4(codes, self.cols)
        # code * scale, with the scales broadcast over the columns: float32 (..., cols)
        weight = quantizer.dequantize(codes, scales, self.spec.group_size)

        if self.has_protected:
            if rows is not None:
                raise NotImplementedError("row lookup with protected columns is not needed")
            # These columns were quantized to code 0, so they are 0 at this point. Overwrite
            # them with the stored FP16 values: (rows, k) written into k columns of `weight`.
            weight[:, self.protected_idx.long()] = self.protected_values.to(torch.float32)
        return weight

    def extra_repr(self):
        """Shown by print(model): matrix size, storage format and number of protected columns."""
        text = f"{self.rows}x{self.cols}, {self.spec.label}"
        if self.has_protected:
            text += f", {len(self.protected_idx)} protected columns"
        return text


class QuantizedLinear(torch.nn.Module):
    """Replacement for CustomLinear: same y = x W^T + b, with W dequantized on every call.

    Used for the MLP layers fc1 (d_model -> 4 d_model) and fc2 (4 d_model -> d_model) of
    every block and for the output head (d_model -> vocab_size).
    """

    def __init__(self, linear, spec, protected_cols=None):
        """
        param linear         : the trained CustomLinear to replace; its weight has shape
                               (output_size, input_size) and is not modified
        param spec           : QuantSpec for the weight ("fp16", "int8" or "int4")
        param protected_cols : optional indices of input channels (columns of the weight)
                               whose weights are kept in FP16 (experiment E4)
        """
        super().__init__()
        self.qweight = QuantizedWeight(linear.weight, spec, protected_cols)
        # The bias is copied unchanged (see the module docstring) and frozen, because
        # post-training quantization trains nothing.
        self.bias = torch.nn.Parameter(linear.bias.detach().clone(), requires_grad=False)  # FP32

    def forward(self, x):
        """
        param x : FP32 activations of shape (..., input_size)
        returns : FP32 tensor of shape (..., output_size)
        """
        # dequantize() gives the FP32 matrix (output_size, input_size); from here on the
        # computation is the same expression as CustomLinear.forward
        return x @ self.qweight.dequantize().T + self.bias


class QuantizedEmbedding(torch.nn.Module):
    """Replacement for CustomEmbedding. Only the rows that are looked up are dequantized.

    The table has shape (num_embeddings, embedding_dim), so with per-channel scales every
    token (or position) vector has its own scale. There is no protected-column option here:
    an embedding table is indexed, not multiplied by an activation vector, so it has no input
    activations by which channels could be ranked.
    """

    def __init__(self, embedding, spec):
        """
        param embedding : the trained CustomEmbedding to replace (not modified)
        param spec      : QuantSpec for the table ("fp16", "int8" or "int4")
        """
        super().__init__()
        self.qweight = QuantizedWeight(embedding.weight, spec)

    def forward(self, x):
        """
        param x : long tensor of indices of any shape, e.g. (batch_size, sequence_length)
                  token ids or (sequence_length,) positions
        returns : FP32 tensor of shape x.shape + (embedding_dim,), equal to indexing the
                  fully dequantized table with x
        """
        return self.qweight.dequantize(rows=x)


class QuantizedMHA(CustomMHA):
    """Replacement for CustomMHA with W_qkv and/or W_o stored in reduced precision.

    The attention computation itself is inherited unchanged from CustomMHA.forward. That code
    reads `self.W_qkv` and `self.W_o`; here those two names are read-only properties that
    return the dequantized FP32 matrix (or an unchanged FP32 copy of the matrix when it was
    not selected for quantization, as in the layer-sensitivity experiment E3).

    Shapes: W_qkv is (3 * d_model, d_model) and W_o is (d_model, d_model), both stored as
    (output channels, input channels). Rows [0, D) of W_qkv produce the queries, [D, 2D) the
    keys and [2D, 3D) the values, so per-channel scales give every query, key and value
    dimension its own scale, while a per-tensor scale is shared by all three projections.

    CustomMHA.forward reads each of the two names once, so each matrix is dequantized once
    per forward pass. The two matrices may use different specs (mixed precision).
    """

    def __init__(self, mha, spec_qkv=None, spec_o=None, protected_qkv=None, protected_o=None):
        """
        param mha           : the trained CustomMHA to replace (not modified)
        param spec_qkv      : QuantSpec for W_qkv; None or an "fp32" spec keeps it in FP32
        param spec_o        : QuantSpec for W_o; None or an "fp32" spec keeps it in FP32
        param protected_qkv : optional indices of input channels of W_qkv kept in FP16 (E4);
                              ignored when W_qkv stays in FP32
        param protected_o   : the same for W_o
        """
        # CustomMHA.__init__ would allocate fresh FP32 parameters under the names W_qkv and
        # W_o, which are properties here, so the module is set up by hand.
        torch.nn.Module.__init__(self)
        self.d_model, self.n_heads, self.d_head = mha.d_model, mha.n_heads, mha.d_head
        # the inherited forward passes the head outputs through self.pre_o, so it must exist
        self.pre_o = torch.nn.Identity()
        # stored under private names because W_qkv and W_o themselves are the properties below
        self._qkv = self._wrap(mha.W_qkv, spec_qkv, protected_qkv)
        self._o = self._wrap(mha.W_o, spec_o, protected_o)

    @staticmethod
    def _wrap(weight, spec, protected_cols):
        """Choose the holder of one matrix: _FP32Weight if it is not quantized (the protected
        columns are then ignored), QuantizedWeight otherwise. Both offer dequantize()."""
        if spec is None or spec.precision == "fp32":
            return _FP32Weight(weight)
        return QuantizedWeight(weight, spec, protected_cols)

    @property
    def W_qkv(self):
        """FP32 (3 * d_model, d_model) matrix, rebuilt from the stored form on every access."""
        return self._qkv.dequantize()

    @property
    def W_o(self):
        """FP32 (d_model, d_model) output projection, rebuilt on every access."""
        return self._o.dequantize()


class _FP32Weight(torch.nn.Module):
    """An untouched FP32 matrix with the same dequantize() interface as QuantizedWeight.

    It lets QuantizedMHA treat a quantized and an unquantized matrix alike. The matrix is a
    frozen Parameter named `weight`, so convert.storage_report() counts it as FP32 storage.
    """

    def __init__(self, weight):
        """param weight : the FP32 matrix to hold; it is copied, the source is not modified"""
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=False)

    def dequantize(self):
        """Return the stored FP32 Parameter itself; there is nothing to convert."""
        return self.weight
