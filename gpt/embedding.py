"""Embedding table written from scratch (Assignment 2), used in place of torch.nn.Embedding.

GPTModel (gpt/gpt.py) has two of them: the token embedding, one row per vocabulary entry, and
the learned position embedding, one row per position 0 .. max_seq_len - 1. Each is a
quantization component of its own ("token_embedding" and "position_embedding" in
quant/convert.py), quantized by replacing the module with a QuantizedEmbedding
(quant/layers.py).
"""
import torch


class CustomEmbedding(torch.nn.Module):
    """Assignment 2 embedding: a (num_embeddings, embedding_dim) table indexed by integer ids.

    An embedding is a lookup, not a matrix product: forward only reads the rows it is asked
    for. Row i is the vector of id i, so quantizing this table "per channel" (one scale per
    row, see quant/quantizer.py) gives every token, or every position, its own scale.
    """

    def __init__(self, num_embeddings, embedding_dim):
        """
        param num_embeddings : (int) number of rows, i.e. the number of distinct ids
        param embedding_dim : (int) length of the vector stored for each id
        """
        super().__init__()
        # same small Gaussian initialization (standard deviation 0.01) as CustomLinear
        self.weight = torch.nn.Parameter(0.01 * torch.randn((num_embeddings, embedding_dim)))

    def forward(self, x):
        """
        param x : (long tensor) ids of any shape, each in [0, num_embeddings)
        returns : a float tensor of size x.shape + (embedding_dim,)
        """
        # Integer indexing selects one row per id and keeps the shape of x in front:
        # token ids (B, S) -> (B, S, D), position ids (S,) -> (S, D).
        return self.weight[x]
