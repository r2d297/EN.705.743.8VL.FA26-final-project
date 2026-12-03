"""Turn a trained FP32 GPTModel into a quantized one, and measure what it stores."""

import copy

import torch

from .layers import QuantizedEmbedding, QuantizedLinear, QuantizedMHA

# The six groups of weight matrices in the model. Experiment E3 quantizes one at a time.
COMPONENTS = ("token_embedding", "position_embedding", "W_qkv", "W_o", "mlp", "output_head")


def linear_weight_names(model):
    """Names of every matrix that multiplies an activation vector (everything except the
    embedding tables), in forward order. These are the keys of the `protected` argument of
    quantize_model() and of the statistics returned by calibrate.collect_input_absmax()."""
    names = []
    for i in range(len(model.layers)):
        names += [f"layers.{i}.mha.W_qkv", f"layers.{i}.mha.W_o", f"layers.{i}.fc1", f"layers.{i}.fc2"]
    return names + ["output"]


def get_linear_weight(model, name):
    """Fetch the FP32 weight tensor of an (unquantized) model by its linear_weight_names() key."""
    module = model
    for part in name.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module if isinstance(module, torch.Tensor) else module.weight


def quantize_model(model, spec, components=COMPONENTS, protected=None, overrides=None):
    """Return a quantized copy of a trained FP32 GPTModel. The original is left untouched and
    nothing is retrained: this is post-training quantization.

    param model      : an FP32 GPTModel
    param spec       : a QuantSpec applied to every selected weight matrix
    param components : which of COMPONENTS to quantize; the others stay in FP32
    param protected  : optional {weight name: 1-D long tensor of input-channel indices} for
                       the outlier-aware variant (E4). Those columns are kept in FP16.
    param overrides  : optional {component: QuantSpec} giving some components a different
                       format than `spec` (mixed precision, e.g. W_qkv in INT8 and the rest INT4)
    """
    unknown = (set(components) | set(overrides or {})) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"unknown components {sorted(unknown)}; choose from {COMPONENTS}")
    qmodel = copy.deepcopy(model).eval()
    protected = protected or {}
    overrides = overrides or {}

    def spec_for(component):
        """The format of one component, or None when it stays in FP32."""
        if component not in components:
            return None
        chosen = overrides.get(component, spec)
        return None if chosen.precision == "fp32" else chosen

    if spec_for("token_embedding"):
        qmodel.token_embedding = QuantizedEmbedding(qmodel.token_embedding, spec_for("token_embedding"))
    if spec_for("position_embedding"):
        qmodel.position_embedding = QuantizedEmbedding(qmodel.position_embedding, spec_for("position_embedding"))

    for i, block in enumerate(qmodel.layers):
        if spec_for("W_qkv") or spec_for("W_o"):
            block.mha = QuantizedMHA(
                block.mha, spec_for("W_qkv"), spec_for("W_o"),
                protected_qkv=protected.get(f"layers.{i}.mha.W_qkv") if spec_for("W_qkv") else None,
                protected_o=protected.get(f"layers.{i}.mha.W_o") if spec_for("W_o") else None)
        if spec_for("mlp"):
            block.fc1 = QuantizedLinear(block.fc1, spec_for("mlp"), protected.get(f"layers.{i}.fc1"))
            block.fc2 = QuantizedLinear(block.fc2, spec_for("mlp"), protected.get(f"layers.{i}.fc2"))

    if spec_for("output_head"):
        qmodel.output = QuantizedLinear(qmodel.output, spec_for("output_head"), protected.get("output"))
    return qmodel


def storage_report(model):
    """Count the bytes a model stores, straight from its state_dict (parameters + buffers).

    returns a dict with
        total_bytes       everything that would be written to disk
        codes_bytes       low-precision weight storage (INT8 / packed INT4 codes, FP16 values)
        scales_bytes      FP32 scale factors
        protected_bytes   FP16 protected columns and their int32 indices (E4)
        fp32_bytes        everything left in FP32: biases, LayerNorm, unquantized matrices
        quantized_weights number of weights held in a QuantizedWeight
        bits_per_weight   (codes + scales + protected) bits per quantized weight, i.e. the real
                          cost of the chosen format including its overhead (32.0 for FP32)
    """
    report = dict(total_bytes=0, codes_bytes=0, scales_bytes=0, protected_bytes=0, fp32_bytes=0,
                  quantized_weights=0)
    for key, tensor in model.state_dict().items():
        nbytes = tensor.numel() * tensor.element_size()
        report["total_bytes"] += nbytes
        leaf = key.rsplit(".", 1)[-1]
        if leaf in ("codes", "data"):
            report["codes_bytes"] += nbytes
        elif leaf == "scales":
            report["scales_bytes"] += nbytes
        elif leaf.startswith("protected_"):
            report["protected_bytes"] += nbytes
        else:
            report["fp32_bytes"] += nbytes

    for module in model.modules():
        if type(module).__name__ == "QuantizedWeight":
            report["quantized_weights"] += module.rows * module.cols

    n = report["quantized_weights"]
    low_precision = report["codes_bytes"] + report["scales_bytes"] + report["protected_bytes"]
    report["bits_per_weight"] = 8 * low_precision / n if n else 32.0
    return report


def estimate_matrix_bytes(rows, cols, spec):
    """Bytes a (rows, cols) weight matrix would occupy when stored with `spec`, including its
    scales. Mirrors what QuantizedWeight actually allocates (the unit tests compare the two);
    used for experiment E6, where GPT-2 is quantized in place and never packed."""
    if spec.precision == "fp32":
        return 4 * rows * cols
    if spec.precision == "fp16":
        return 2 * rows * cols
    code_bytes = rows * cols if spec.bits == 8 else rows * -(-cols // 2)
    n_scales = {"per_tensor": 1, "per_channel": rows,
                "group": rows * -(-cols // (spec.group_size or 1))}[spec.granularity]
    return code_bytes + 4 * n_scales
