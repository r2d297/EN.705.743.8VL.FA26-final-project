"""Fully connected layer written from scratch (Assignment 1), used in place of torch.nn.Linear.

GPTModel (gpt/gpt.py) uses it for the two MLP layers of every transformer block (fc1, fc2) and
for the output head that turns the residual stream into one logit per vocabulary entry. In the
quantization code these are the "mlp" and "output_head" components (quant/convert.py): a
CustomLinear is replaced by a QuantizedLinear that stores the same `weight` in FP16, INT8 or
INT4 and keeps `bias` in FP32 (quant/layers.py).
"""
import torch


class CustomLinear(torch.nn.Module):
    """Assignment 1 linear layer: y = x W^T + b, with W stored as (output_size, input_size).

    This is the layout torch.nn.Linear uses: row i holds the weights of output channel i and
    column j holds the weights that multiply input channel j. The quantizer depends on it: a
    "per-channel" scale is one scale per row (quant/quantizer.py), and the outlier-aware
    variant of experiment E4 keeps whole columns, i.e. input channels, in FP16.
    """

    def __init__(self, input_size, output_size):
        """
        param input_size : (int) length of the input vectors (number of input channels)
        param output_size : (int) length of the output vectors (number of output channels)
        """
        super().__init__()
        # Small Gaussian weights (standard deviation 0.01) and a zero bias: at initialization
        # the outputs are close to zero, so the output head starts from a nearly uniform
        # next-token distribution.
        self.weight = torch.nn.Parameter(0.01 * torch.randn((output_size, input_size)))
        self.bias = torch.nn.Parameter(torch.zeros((output_size,)))

    def forward(self, x):
        """
        param x : (float tensor) of size (..., input_size); inside the GPT this is
            (batch_size, sequence_length, input_size)
        returns : a tensor of size (..., output_size)
        """
        # The matrix product acts on the last axis and broadcasts over all leading axes:
        # (..., input_size) @ (input_size, output_size) -> (..., output_size). The same weights
        # are therefore applied to every position of every sequence independently.
        return x @ self.weight.T + self.bias
