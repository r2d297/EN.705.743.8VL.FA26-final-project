"""Quantized drop-in replacements for the three weight-carrying modules of our GPT.

    CustomLinear    -> QuantizedLinear      (MLP layers fc1 / fc2 and the output head)
    CustomEmbedding -> QuantizedEmbedding   (token and position tables)
    CustomMHA       -> QuantizedMHA         (attention weights W_qkv and W_o)

Each one keeps its weight matrix in a QuantizedWeight, which holds the low-precision storage
(INT8 codes, packed INT4 codes or FP16 values, plus FP32 scales) and converts it back to FP32
inside forward. All arithmetic and all activations stay in FP32, so compared with the FP32
model the ONLY thing that changes is the rounding error in the weights. Biases and LayerNorm
parameters are left in FP32.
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
    group_size  : weights per scale when granularity == "group"
    """
    precision: str = "int8"
    granularity: str = "per_channel"
    group_size: int | None = None

    def __post_init__(self):
        if self.precision not in ("fp32", "fp16", "int8", "int4"):
            raise ValueError(f"unknown precision {self.precision!r}")
        if self.is_integer:
            if self.granularity not in quantizer.GRANULARITIES:
                raise ValueError(f"unknown granularity {self.granularity!r}")
            if self.granularity == "group" and not self.group_size:
                raise ValueError("granularity='group' needs group_size")

    @property
    def is_integer(self):
        return self.precision in ("int8", "int4")

    @property
    def bits(self):
        return {"fp32": 32, "fp16": 16, "int8": 8, "int4": 4}[self.precision]

    @property
    def label(self):
        """Short human-readable name used in tables and plots, e.g. 'INT4 group-32'."""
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
        scales            float32, see quantizer.compute_scales
        protected_idx     int32 (k,)                       optional, experiment E4
        protected_values  float16 (rows, k)                optional, experiment E4

    "Protected" columns are input channels whose weights are kept in FP16 instead of being
    quantized (the outlier-aware variant). dequantize() writes them back over the dequantized
    matrix, so those columns carry FP16 rounding error only.
    """

    def __init__(self, weight, spec, protected_cols=None):
        super().__init__()
        if spec.precision == "fp32":
            raise ValueError("fp32 weights are not wrapped in a QuantizedWeight")
        weight = weight.detach().to(torch.float32)
        self.spec = spec
        self.rows, self.cols = weight.shape
        has_protected = protected_cols is not None and len(protected_cols) > 0

        if spec.precision == "fp16":
            if has_protected:
                raise ValueError("protected columns only make sense for integer precisions")
            self.register_buffer("data", weight.to(torch.float16))
            return

        idx = None
        if has_protected:
            idx = torch.as_tensor(protected_cols, dtype=torch.long, device=weight.device)
        codes, scales = quantizer.quantize(
            weight, spec.bits, spec.granularity, spec.group_size, exclude_cols=idx)
        if spec.bits == 4:
            codes = quantizer.pack_int4(codes)
        self.register_buffer("codes", codes)
        self.register_buffer("scales", scales)
        if has_protected:
            self.register_buffer("protected_idx", idx.to(torch.int32))
            self.register_buffer("protected_values", weight[:, idx].to(torch.float16))

    @property
    def has_protected(self):
        return hasattr(self, "protected_idx")

    def dequantize(self, rows=None):
        """Return the weight as FP32.

        param rows : optional long tensor of row indices of any shape. If given, only those
                     rows are converted and the result has shape rows.shape + (cols,). This
                     is what an embedding lookup needs: it never touches the rest of the table.
        """
        if self.spec.precision == "fp16":
            data = self.data if rows is None else self.data[rows]
            return data.to(torch.float32)

        codes = self.codes if rows is None else self.codes[rows]
        scales = self.scales
        if rows is not None and scales.shape[0] > 1:      # per-tensor has a single shared scale
            scales = scales[rows]
        if self.spec.bits == 4:
            codes = quantizer.unpack_int4(codes, self.cols)
        weight = quantizer.dequantize(codes, scales, self.spec.group_size)

        if self.has_protected:
            if rows is not None:
                raise NotImplementedError("row lookup with protected columns is not needed")
            weight[:, self.protected_idx.long()] = self.protected_values.to(torch.float32)
        return weight

    def extra_repr(self):
        text = f"{self.rows}x{self.cols}, {self.spec.label}"
        if self.has_protected:
            text += f", {len(self.protected_idx)} protected columns"
        return text


class QuantizedLinear(torch.nn.Module):
    """Replacement for CustomLinear: same y = x W^T + b, with W dequantized on every call."""

    def __init__(self, linear, spec, protected_cols=None):
        super().__init__()
        self.qweight = QuantizedWeight(linear.weight, spec, protected_cols)
        self.bias = torch.nn.Parameter(linear.bias.detach().clone(), requires_grad=False)  # FP32

    def forward(self, x):
        return x @ self.qweight.dequantize().T + self.bias


class QuantizedEmbedding(torch.nn.Module):
    """Replacement for CustomEmbedding. Only the rows that are looked up are dequantized."""

    def __init__(self, embedding, spec):
        super().__init__()
        self.qweight = QuantizedWeight(embedding.weight, spec)

    def forward(self, x):
        return self.qweight.dequantize(rows=x)


class QuantizedMHA(CustomMHA):
    """Replacement for CustomMHA with W_qkv and/or W_o stored in reduced precision.

    The attention computation itself is inherited unchanged from CustomMHA.forward. That code
    reads `self.W_qkv` and `self.W_o`; here those two names are properties that return the
    dequantized FP32 matrix (or the original FP32 Parameter when that matrix was not selected
    for quantization, as in the layer-sensitivity experiment E3).
    """

    def __init__(self, mha, spec_qkv=None, spec_o=None, protected_qkv=None, protected_o=None):
        # CustomMHA.__init__ would allocate fresh FP32 parameters, so set the module up by hand.
        torch.nn.Module.__init__(self)
        self.d_model, self.n_heads, self.d_head = mha.d_model, mha.n_heads, mha.d_head
        self.pre_o = torch.nn.Identity()
        self._qkv = self._wrap(mha.W_qkv, spec_qkv, protected_qkv)
        self._o = self._wrap(mha.W_o, spec_o, protected_o)

    @staticmethod
    def _wrap(weight, spec, protected_cols):
        if spec is None or spec.precision == "fp32":
            return _FP32Weight(weight)
        return QuantizedWeight(weight, spec, protected_cols)

    @property
    def W_qkv(self):
        return self._qkv.dequantize()

    @property
    def W_o(self):
        return self._o.dequantize()


class _FP32Weight(torch.nn.Module):
    """An untouched FP32 matrix with the same dequantize() interface as QuantizedWeight."""

    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=False)

    def dequantize(self):
        return self.weight
