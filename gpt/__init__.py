"""The FP32 GPT from the course assignments (the baseline that experiments E1-E5 compare against).

linear.py / embedding.py   Assignment 1-2 building blocks
mha.py                     Assignment 3 causal multi-head attention
gpt.py                     Assignment 4 pre-norm GPT
tokenizer*.py              Assignment 2 BPE tokenizer and its trainer
sampler.py                 Assignment 7 sampler (temperature / top-k / top-p)

How the rest of the project uses this package:
    train.py         builds a GPTModel, trains it in FP32 and writes it with save_checkpoint
    experiments.py   reloads the checkpoints with load_checkpoint; each loaded model is the FP32
                     reference for the quantized models derived from it
    plots.py         loads one checkpoint for the weight-histogram figure
    quant/           replaces CustomLinear / CustomEmbedding / CustomMHA by modules that hold the
                     same weights in FP16, INT8 or INT4 (quant/layers.py, quant/convert.py)
    data.py          trains the BPE tokenizer and encodes the books with it
    evaluate.py      draws the qualitative text samples with the sampler

Only the model classes and the checkpoint helpers are re-exported below. The tokenizer, its
trainer and the sampler are imported from their own modules (gpt.tokenizer,
gpt.tokenizer_trainer, gpt.sampler). The optional experiment E6 does not use this model: it
quantizes a pretrained Hugging Face GPT-2 and compares against that model in FP32.
"""
from .linear import CustomLinear
from .embedding import CustomEmbedding
from .mha import CustomMHA
from .gpt import GPTModel, TransformerDecoderBlock, load_checkpoint, save_checkpoint

__all__ = [
    "CustomLinear", "CustomEmbedding", "CustomMHA",
    "GPTModel", "TransformerDecoderBlock", "load_checkpoint", "save_checkpoint",
]
