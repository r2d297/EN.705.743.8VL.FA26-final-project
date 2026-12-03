"""Causal multi-head self-attention, the one place in the model where tokens exchange information.

Every TransformerDecoderBlock (gpt/gpt.py) contains one CustomMHA. Its two weight matrices are
quantization components of their own, "W_qkv" and "W_o" (quant/convert.py). quant/layers.py
subclasses this module as QuantizedMHA and inherits forward() unchanged, so the FP32 and the
quantized model run the same attention code and differ only in the weight values they read.

Shape symbols used in the comments below:
    B  batch size          S  sequence length (number of tokens)
    D  d_model             h  number of heads         d  = D / h, the vector length of one head
"""
import math

import torch


class CustomMHA(torch.nn.Module):
    """Causal multi-head self-attention (Assignment 3 / 4 implementation).

    Queries, keys and values are computed with W_qkv, the scores QK^T / sqrt(d_head) are
    masked so that position i only attends to positions j <= i, softmaxed, applied to V and
    passed through the output projection W_o. There are no bias terms.

    The only change from the assignment version is `pre_o`, a parameter-free Identity that the
    concatenated head outputs pass through right before W_o. It does nothing in forward; it
    exists so that the calibration code (quant/calibrate.py) can attach a forward pre-hook to
    it and observe the input of W_o, which is otherwise internal to this module.
    """

    def __init__(self, d_model, n_heads):
        """
        param d_model : (int) the length of vectors used in this model
        param n_heads : (int) the number of attention heads; must evenly divide d_model
        raises ValueError if d_model is not a multiple of n_heads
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
        # One combined (3D, D) matrix computes Q, K and V with a single product. It is also
        # quantized as one matrix: with a per-tensor scale the Q, K and V rows share one scale,
        # with per-channel scales each of the 3D rows has its own.
        self.W_qkv = torch.nn.Parameter(torch.empty(3 * d_model, d_model))
        self.W_o = torch.nn.Parameter(torch.empty(d_model, d_model))
        # Xavier (Glorot) uniform initialization chooses the range from fan-in + fan-out, so
        # the projections neither shrink nor blow up their inputs at the start of training.
        torch.nn.init.xavier_uniform_(self.W_qkv)
        torch.nn.init.xavier_uniform_(self.W_o)

        self.pre_o = torch.nn.Identity()  # hook point only (see class docstring)

    def forward(self, x):
        """
        param x : (tensor) an input batch of size (batch_size, sequence_length, d_model)
        returns : a tensor of the same size with attention computed for each batch entry

        Output position i depends only on input positions 0..i (causal mask), which is what
        lets the model be trained on all positions of a sequence at once.

        self.W_qkv and self.W_o are each read exactly once. In QuantizedMHA these two names are
        properties that rebuild the FP32 matrix from its low-precision storage, so one forward
        pass dequantizes each quantized matrix once.
        """
        B, S, D = x.shape
        h, d = self.n_heads, self.d_head

        # queries Q, keys K, values V, each of shape (B, S, D)
        qkv = x @ self.W_qkv.T                       # (B, S, 3D)
        # split(D) cuts the last axis into three pieces of length D, in the row order of W_qkv
        Q, K, V = qkv.split(D, dim=-1)

        # (B,S,D) -> (B,S,h,d) splits each token's vector into h pieces; the transpose then moves
        # the head axis in front of the sequence axis so every head attends independently.
        # Q, K and V all end up as (B, h, S, d).
        Q = Q.reshape(B, S, h, d).transpose(1, 2)    # (B, h, S, d)
        K = K.reshape(B, S, h, d).transpose(1, 2)
        V = V.reshape(B, S, h, d).transpose(1, 2)

        # scaled dot-product scores; each head works on vectors of length d = D/h.
        # scores[b, k, i, j] is the dot product of query i with key j in head k. Dividing by
        # sqrt(d) keeps the spread of the scores independent of the head size, so the softmax
        # does not saturate when d is large.
        scores = Q @ K.transpose(-2, -1) / math.sqrt(d)   # (B, h, S, S)

        # causal mask: mask[i, j] is True when key j is at or before query i. Future positions
        # get -inf (not 0) so that they are exactly 0 after the softmax.
        # The (S, S) mask broadcasts over the batch and head axes. Every row keeps its diagonal
        # entry, so no row is entirely -inf. The mask is rebuilt for the current S on each call
        # instead of being registered as a buffer; it therefore never enters the state_dict,
        # which is what the storage accounting (quant.convert.storage_report) counts.
        mask = torch.tril(torch.ones(S, S, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~mask, float("-inf"))
        # softmax over the key axis: row i becomes a probability distribution over keys j <= i
        attn = torch.softmax(scores, dim=-1)         # (B, h, S, S)

        # each output vector is the attention-weighted average of the value vectors
        out = attn @ V                               # (B, h, S, d)

        # undo the transpose so the h pieces of one token are adjacent again, then merge them
        # (reshape, not view: the transposed tensor is no longer contiguous in memory)
        out = out.transpose(1, 2).reshape(B, S, D)   # (B, S, D)

        # output projection: W_o mixes the outputs of the h heads into the single D-vector that
        # the block adds to the residual stream. pre_o returns its input unchanged.
        return self.pre_o(out) @ self.W_o.T          # (B, S, D)
