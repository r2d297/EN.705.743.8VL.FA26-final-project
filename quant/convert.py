"""Turn a trained FP32 GPTModel into a quantized one, and measure what it stores.

This module sits between the quantized layer classes (layers.py) and the experiments:

    quantize_model()          deep-copies a trained gpt.GPTModel and swaps its weight-carrying
                              modules for QuantizedEmbedding / QuantizedMHA / QuantizedLinear.
                              Experiments E1-E5 (experiments.py) build their models with it.
    storage_report()          counts the bytes of any model, FP32 or quantized, from its
                              state_dict. It supplies the storage, compression and
                              bits-per-weight columns of the results and the static part of
                              evaluate.peak_inference_memory().
    estimate_matrix_bytes()   the codes and scales of one matrix as a closed formula, for a
                              matrix that is never packed (hf_gpt2.py, experiment E6).
    linear_weight_names(),    the naming scheme shared with calibrate.py for the outlier-aware
    get_linear_weight()       variant (E4); plots.py uses it to load a single matrix.

Layout convention, the same everywhere in the project: a weight matrix has shape
(rows, cols) = (output channels, input channels). In a linear layer y = x W^T + b, row i holds
the weights that produce output y_i and column j holds the weights that multiply input feature
x_j. In an embedding table a row is the vector of one token (or one position). "Per-channel"
scales are therefore one scale per ROW, while the "protected" channels of E4 are COLUMNS.
"""

import copy

import torch

from .layers import QuantizedEmbedding, QuantizedLinear, QuantizedMHA

# The six groups of weight matrices in the model. Experiment E3 quantizes one at a time.
# With D = d_model, as (rows, cols) = (output channels, input channels):
#   token_embedding      (vocab_size, D)    one row per token
#   position_embedding   (max_seq_len, D)   one row per position
#   W_qkv                (3D, D)            query / key / value projection of every block
#   W_o                  (D, D)             attention output projection of every block
#   mlp                  fc1 (4D, D) and fc2 (D, 4D) of every block
#   output_head          (vocab_size, D)    one row per token logit
# These are all the 2-D parameters of a GPTModel. The 1-D ones (biases, LayerNorm weights and
# biases) are never quantized.
COMPONENTS = ("token_embedding", "position_embedding", "W_qkv", "W_o", "mlp", "output_head")


def linear_weight_names(model):
    """Names of every matrix that multiplies an activation vector (everything except the
    embedding tables), in forward order. These are the keys of the `protected` argument of
    quantize_model() and of the statistics returned by calibrate.collect_input_absmax().

    The embedding tables are left out because they are only indexed by an integer id: no
    activation is multiplied by them, so they have no input channel to score or to protect.

    param model : a GPTModel (only the number of blocks, len(model.layers), is read)

    returns a list of str: four names per block, then the output head. With D = d_model:
        layers.{i}.mha.W_qkv   (3D, D)           input = norm1 output
        layers.{i}.mha.W_o     (D, D)            input = concatenated head outputs
        layers.{i}.fc1         (4D, D)           input = norm2 output
        layers.{i}.fc2         (D, 4D)           input = ReLU(fc1) output
        output                 (vocab_size, D)   input = final LayerNorm output
    The second dimension is the number of input channels. Each name is also an attribute path
    inside the FP32 model (to the Parameter for W_qkv and W_o, to the CustomLinear module for
    the others), which is how get_linear_weight() resolves it.
    """
    names = []
    for i in range(len(model.layers)):
        names += [f"layers.{i}.mha.W_qkv", f"layers.{i}.mha.W_o", f"layers.{i}.fc1", f"layers.{i}.fc2"]
    return names + ["output"]


def get_linear_weight(model, name):
    """Fetch the FP32 weight tensor of an (unquantized) model by its linear_weight_names() key.

    param model : an FP32 GPTModel. A quantized copy is not supported: QuantizedLinear keeps
                  its matrix in `qweight` and has no `.weight` attribute, and the W_qkv / W_o
                  of a QuantizedMHA are dequantized values, not the original weights.
    param name  : dotted attribute path, e.g. "layers.0.mha.W_qkv" or "output"

    returns the (out_features, in_features) float32 Parameter itself, not a copy
    """
    module = model
    for part in name.split("."):
        # a numeric part indexes the ModuleList `layers`; every other part is an attribute
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    # W_qkv and W_o are Parameters stored directly on CustomMHA, so the walk already ended on
    # the tensor; fc1, fc2 and output are CustomLinear modules whose matrix is `.weight`
    return module if isinstance(module, torch.Tensor) else module.weight


def quantize_model(model, spec, components=COMPONENTS, protected=None, overrides=None):
    """Return a quantized copy of a trained FP32 GPTModel. The original is left untouched and
    nothing is retrained: this is post-training quantization.

    Only the storage of the selected weight matrices changes. The copy runs the same forward
    code in FP32 on weights that are dequantized on the fly (see layers.py), so any difference
    in its logits is caused by the rounding error of those weights alone.

    param model      : an FP32 GPTModel
    param spec       : a QuantSpec applied to every selected weight matrix
    param components : which of COMPONENTS to quantize; the others stay in FP32
    param protected  : optional {weight name: 1-D long tensor of input-channel indices} for
                       the outlier-aware variant (E4). Those columns are kept in FP16.
                       Keys are linear_weight_names() entries (the embedding tables cannot be
                       protected); a matrix without an entry, or one that stays in FP32, is
                       not affected. Integer formats only: a non-empty entry for a matrix
                       stored in FP16 makes QuantizedWeight raise ValueError.
    param overrides  : optional {component: QuantSpec} giving some components a different
                       format than `spec` (mixed precision, e.g. W_qkv in INT8 and the rest INT4).
                       An override of QuantSpec("fp32") leaves that component in FP32. An
                       override for a component that is not in `components` has no effect.

    returns a new GPTModel in eval mode, on the same device as `model`, whose selected modules
    are replaced by their quantized counterparts. It is called exactly like the original.
    raises ValueError if `components` or `overrides` name something that is not in COMPONENTS.
    """
    # A misspelled name would otherwise just never match below and silently leave that
    # component in FP32.
    unknown = (set(components) | set(overrides or {})) - set(COMPONENTS)
    if unknown:
        raise ValueError(f"unknown components {sorted(unknown)}; choose from {COMPONENTS}")
    # Deep copy: the caller keeps its FP32 model, which every experiment needs afterwards as
    # the reference the quantized model is compared with. eval() switches dropout off.
    qmodel = copy.deepcopy(model).eval()
    protected = protected or {}
    overrides = overrides or {}

    def spec_for(component):
        """The format of one component, or None when it stays in FP32.

        None covers both reasons for staying in FP32 (not selected, or its format is "fp32"),
        so the code below can simply test `if spec_for(...)`.
        """
        if component not in components:
            return None
        chosen = overrides.get(component, spec)
        return None if chosen.precision == "fp32" else chosen

    # Embedding tables: quantized like any other matrix (a row, i.e. one token or position, is
    # the "output channel"). They take no `protected` argument: nothing multiplies their columns.
    if spec_for("token_embedding"):
        qmodel.token_embedding = QuantizedEmbedding(qmodel.token_embedding, spec_for("token_embedding"))
    if spec_for("position_embedding"):
        qmodel.position_embedding = QuantizedEmbedding(qmodel.position_embedding, spec_for("position_embedding"))

    for i, block in enumerate(qmodel.layers):
        # W_qkv and W_o live in the same attention module, so one QuantizedMHA replaces it as
        # soon as either is selected. A matrix whose spec is None is carried over unchanged in
        # FP32 inside the new module, which is what lets E3 quantize the two separately.
        if spec_for("W_qkv") or spec_for("W_o"):
            block.mha = QuantizedMHA(
                block.mha, spec_for("W_qkv"), spec_for("W_o"),
                protected_qkv=protected.get(f"layers.{i}.mha.W_qkv") if spec_for("W_qkv") else None,
                protected_o=protected.get(f"layers.{i}.mha.W_o") if spec_for("W_o") else None)
        # The two MLP matrices form one component. fc1 is (4D, D) and fc2 is (D, 4D), so fc2
        # has four times as many input channels (columns) that can be protected.
        if spec_for("mlp"):
            block.fc1 = QuantizedLinear(block.fc1, spec_for("mlp"), protected.get(f"layers.{i}.fc1"))
            block.fc2 = QuantizedLinear(block.fc2, spec_for("mlp"), protected.get(f"layers.{i}.fc2"))

    # Output head (vocab_size, D): row t produces the logit of token t from the final LayerNorm
    # output. In our model it is a separate matrix from the token embedding (no weight tying),
    # so the two are separate components; compare hf_gpt2.py, where GPT-2 ties them.
    if spec_for("output_head"):
        qmodel.output = QuantizedLinear(qmodel.output, spec_for("output_head"), protected.get("output"))
    return qmodel


def storage_report(model):
    """Count the bytes a model stores, straight from its state_dict (parameters + buffers).

    Every tensor of the state_dict contributes numel() * element_size() bytes, so the count
    reflects the dtypes that are really allocated and not a nominal bit width: an INT8 code is
    1 byte, two INT4 codes share 1 byte (they are packed, see quantizer.pack_int4), an FP16
    value is 2 bytes, an FP32 value or an int32 index is 4 bytes. Each tensor is assigned to a
    category by the last part of its state_dict key, i.e. by the buffer names that
    QuantizedWeight registers.

    param model : any torch.nn.Module; here an FP32 GPTModel or the result of quantize_model()

    returns a dict with
        total_bytes       everything that would be written to disk (tensor data only, without
                          the overhead of the file format)
        codes_bytes       low-precision weight storage (INT8 / packed INT4 codes, FP16 values)
        scales_bytes      FP32 scale factors
        protected_bytes   FP16 protected columns and their int32 indices (E4)
        fp32_bytes        every other tensor; in our models these are all FP32: biases,
                          LayerNorm parameters and the matrices that were not quantized
        quantized_weights number of weights held in a QuantizedWeight (rows * cols of each,
                          protected columns included); FP16 matrices count as well
        bits_per_weight   (codes + scales + protected) bits per quantized weight, i.e. the real
                          cost of the chosen format including its overhead. Defined as 32.0
                          when the model contains no QuantizedWeight.
    The four *_bytes categories add up to total_bytes.
    """
    report = dict(total_bytes=0, codes_bytes=0, scales_bytes=0, protected_bytes=0, fp32_bytes=0,
                  quantized_weights=0)
    for key, tensor in model.state_dict().items():
        nbytes = tensor.numel() * tensor.element_size()      # element_size(): bytes per value
        report["total_bytes"] += nbytes
        # e.g. "layers.0.fc1.qweight.codes" -> "codes"
        leaf = key.rsplit(".", 1)[-1]
        if leaf in ("codes", "data"):            # "data" is the FP16 copy of a whole matrix
            report["codes_bytes"] += nbytes
        elif leaf == "scales":
            report["scales_bytes"] += nbytes
        elif leaf.startswith("protected_"):      # protected_idx and protected_values
            report["protected_bytes"] += nbytes
        else:
            report["fp32_bytes"] += nbytes

    for module in model.modules():
        # matched by class name, so this module does not have to import QuantizedWeight
        if type(module).__name__ == "QuantizedWeight":
            # the logical number of weights, not the number of stored elements (a packed INT4
            # buffer has only half as many)
            report["quantized_weights"] += module.rows * module.cols

    # Average cost of one quantized weight, with its share of the scales and of the protected
    # columns. A protected column pays twice: its codes are still stored (as zeros) next to its
    # FP16 values. Matrices left in FP32 are in neither the numerator nor the denominator.
    n = report["quantized_weights"]
    low_precision = report["codes_bytes"] + report["scales_bytes"] + report["protected_bytes"]
    report["bits_per_weight"] = 8 * low_precision / n if n else 32.0
    return report


def estimate_matrix_bytes(rows, cols, spec):
    """Bytes a (rows, cols) weight matrix would occupy when stored with `spec`, including its
    scales. Equals what a QuantizedWeight without protected columns allocates (the unit tests
    compare the two); used for experiment E6, where GPT-2 is quantized in place, never packed.

    param rows : number of output channels
    param cols : number of input channels
    param spec : the QuantSpec to price

    returns an int:
        fp32   4 * rows * cols
        fp16   2 * rows * cols
        int8   rows * cols              one int8 code per weight
        int4   rows * ceil(cols / 2)    two codes per byte, every row packed on its own
    plus, for int8 and int4, 4 bytes per FP32 scale: 1 scale (per_tensor), `rows` scales
    (per_channel) or rows * ceil(cols / group_size) scales (group).
    Protected columns are not included; hf_gpt2.gpt2_storage_report() adds them on top.
    """
    if spec.precision == "fp32":
        return 4 * rows * cols
    if spec.precision == "fp16":
        return 2 * rows * cols
    # -(-a // b) is ceil(a / b): a row with an odd number of INT4 codes is padded to a full byte
    code_bytes = rows * cols if spec.bits == 8 else rows * -(-cols // 2)
    # All three dict entries are evaluated whatever the granularity, so `or 1` keeps the
    # "group" entry computable when group_size is None (per_tensor and per_channel specs).
    n_scales = {"per_tensor": 1, "per_channel": rows,
                "group": rows * -(-cols // (spec.group_size or 1))}[spec.granularity]
    return code_bytes + 4 * n_scales
