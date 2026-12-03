import torch


class CustomLinear(torch.nn.Module):
    """Assignment 1 linear layer: y = x W^T + b, with W stored as (output_size, input_size)."""

    def __init__(self, input_size, output_size):
        super().__init__()
        self.weight = torch.nn.Parameter(0.01 * torch.randn((output_size, input_size)))
        self.bias = torch.nn.Parameter(torch.zeros((output_size,)))

    def forward(self, x):
        return x @ self.weight.T + self.bias
