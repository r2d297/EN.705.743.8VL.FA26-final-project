"""Post-training weight quantization for the assignment GPT, written from scratch.

quantizer.py   the math: scales, round-to-nearest codes, dequantization, INT4 bit packing
layers.py      QuantizedWeight and the quantized Linear / Embedding / MHA modules
convert.py     quantize_model(): swap the modules of a trained FP32 GPT; storage accounting
calibrate.py   activation statistics and channel selection for the outlier-aware variant
hf_gpt2.py     the same quantizer applied in place to a pretrained Hugging Face GPT-2 (E6)

Each file builds on the ones above it: the quantizer works on bare tensors, the layers wrap
those tensors in modules that dequantize inside forward, and convert.py puts the modules into
a copy of a trained model. Everything is implemented with plain PyTorch tensor operations; no
quantization library is imported.

The pattern experiments.py follows for E1-E5:

    from quant import QuantSpec, quantize_model, storage_report

    qmodel = quantize_model(fp32_model, QuantSpec("int4", "group", 32))   # FP32 model untouched
    report = storage_report(qmodel)                                       # bytes it stores
"""
# The names below are re-exported so that callers can write `from quant import ...`.
# calibrate.py and hf_gpt2.py are imported by their full module path where they are needed
# (experiments.py), and the low-level functions are reached as `quant.quantizer.<name>`.
from .layers import QuantSpec, QuantizedEmbedding, QuantizedLinear, QuantizedMHA, QuantizedWeight
from .convert import (COMPONENTS, estimate_matrix_bytes, linear_weight_names, quantize_model,
                      storage_report)

__all__ = [
    "QuantSpec", "QuantizedWeight", "QuantizedLinear", "QuantizedEmbedding", "QuantizedMHA",
    "COMPONENTS", "quantize_model", "storage_report", "linear_weight_names", "estimate_matrix_bytes",
]
