"""Post-training weight quantization for the assignment GPT, written from scratch.

quantizer.py   the math: scales, round-to-nearest codes, dequantization, INT4 bit packing
layers.py      QuantizedWeight and the quantized Linear / Embedding / MHA modules
convert.py     quantize_model(): swap the modules of a trained FP32 GPT; storage accounting
calibrate.py   activation statistics and channel selection for the outlier-aware variant
"""
from .layers import QuantSpec, QuantizedEmbedding, QuantizedLinear, QuantizedMHA, QuantizedWeight
from .convert import (COMPONENTS, estimate_matrix_bytes, linear_weight_names, quantize_model,
                      storage_report)

__all__ = [
    "QuantSpec", "QuantizedWeight", "QuantizedLinear", "QuantizedEmbedding", "QuantizedMHA",
    "COMPONENTS", "quantize_model", "storage_report", "linear_weight_names", "estimate_matrix_bytes",
]
