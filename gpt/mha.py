import math

import torch


class CustomMHA(torch.nn.Module):
    """Causal multi-head self-attention (Assignment 3 / 4 implementation).

    Queries, keys and values are computed with W_qkv, the scores QK^T / sqrt(d_head) are
    masked so that position i only attends to positions j <= i, softmaxed, applied to V and
    passed through the output projection W_o. There are no bias terms.

    The only change from the assignment version is `pre_o`, a parameter-free Identity that the
    concatenated head outputs pass through right before W_o. It does nothing in forward; it
    exists so that the calibration code (quant/calibrate.py) can attach a standard forward hook
    and observe the input of W_o, which is otherwise internal to this module.
    """

    def __init__(self, d_model, n_heads):
        """
        param d_model : (int) the length of vectors used in this model
        param n_heads : (int) the number of attention heads; must evenly divide d_model
        """
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # Both are stored the way torch.nn.Linear stores its weight, (out_features, in_features),
        # so they are applied as x @ W.T. Rows [0,D) of W_qkv produce Q, rows [D,2D) produce K
        # and rows [2D,3D) produce V.
        self.W_qkv = torch.nn.Parameter(torch.empty(3 * d_model, d_model))
        self.W_o = torch.nn.Parameter(torch.empty(d_model, d_model))
        torch.nn.init.xavier_uniform_(self.W_qkv)
        torch.nn.init.xavier_uniform_(self.W_o)

        self.pre_o = torch.nn.Identity()  # hook point only (see class docstring)

    def forward(self, x):
        """
        param x : (tensor) an input batch of size (batch_size, sequence_length, d_model)
        returns : a tensor of the same size with attention computed for each batch entry
        """
        B, S, D = x.shape
        h, d = self.n_heads, self.d_head

        # queries Q, keys K, values V, each of shape (B, S, D)
        qkv = x @ self.W_qkv.T                       # (B, S, 3D)
        Q, K, V = qkv.split(D, dim=-1)

        # (B,S,D) -> (B,S,h,d) splits each token's vector into h pieces; the transpose then moves
        # the head axis in front of the sequence axis so every head attends independently.
        Q = Q.reshape(B, S, h, d).transpose(1, 2)    # (B, h, S, d)
        K = K.reshape(B, S, h, d).transpose(1, 2)
        V = V.reshape(B, S, h, d).transpose(1, 2)

        # scaled dot-product scores; each head works on vectors of length d = D/h
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d)   # (B, h, S, S)

        # causal mask: mask[i, j] is True when key j is at or before query i. Future positions
        # get -inf (not 0) so that they are exactly 0 after the softmax.
        mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)         # (B, h, S, S)

        out = attn @ V                               # (B, h, S, d)

        # undo the transpose so the h pieces of one token are adjacent again, then merge them
        out = out.transpose(1, 2).reshape(B, S, D)   # (B, S, D)

        # output projection
        return self.pre_o(out) @ self.W_o.T          # (B, S, D)
