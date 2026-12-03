import torch

from .embedding import CustomEmbedding
from .linear import CustomLinear
from .mha import CustomMHA


class TransformerDecoderBlock(torch.nn.Module):
    """One pre-norm transformer block (Assignment 4).

    Two sections, each wrapped in a residual connection:
      1) norm1 -> masked multi-head attention
      2) norm2 -> two-layer MLP (D -> 4D -> D, ReLU) -> dropout
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.norm1 = torch.nn.LayerNorm((d_model,))
        self.mha = CustomMHA(d_model, n_heads)

        self.norm2 = torch.nn.LayerNorm((d_model,))
        self.fc1 = CustomLinear(d_model, 4 * d_model)
        self.act = torch.nn.ReLU()
        self.fc2 = CustomLinear(4 * d_model, d_model)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        """x and the returned tensor both have size (batch_size, sequence_length, d_model)."""
        x = x + self.mha(self.norm1(x))
        x = x + self.dropout(self.fc2(self.act(self.fc1(self.norm2(x)))))
        return x


class GPTModel(torch.nn.Module):
    """The GPT from Assignment 4: token + position embeddings, a stack of pre-norm decoder
    blocks, a final LayerNorm and a linear output head that produces one logit per token."""

    def __init__(self, d_model, n_heads, layers, vocab_size, max_seq_len, dropout=0.1):
        """
        param d_model : (int) the size of embedding vectors and of the residual stream
        param n_heads : (int) the number of attention heads, evenly divides d_model
        param layers : (int) the number of transformer decoder blocks
        param vocab_size : (int) the number of tokens, i.e. the size of the output vector
        param max_seq_len : (int) the longest sequence the model can process
        param dropout : (float) dropout probability inside each block (training only)
        """
        super().__init__()
        # kept so a checkpoint can rebuild the same architecture (see save_checkpoint)
        self.config = dict(d_model=d_model, n_heads=n_heads, layers=layers,
                           vocab_size=vocab_size, max_seq_len=max_seq_len, dropout=dropout)
        self.max_seq_len = max_seq_len

        self.token_embedding = CustomEmbedding(vocab_size, d_model)
        self.position_embedding = CustomEmbedding(max_seq_len, d_model)

        self.layers = torch.nn.ModuleList(
            [TransformerDecoderBlock(d_model, n_heads, dropout) for _ in range(layers)])

        # with pre-norm blocks the residual stream leaving the last block is never normalized,
        # so (as in GPT-2) a final LayerNorm is applied before the output layer
        self.norm = torch.nn.LayerNorm((d_model,))
        self.output = CustomLinear(d_model, vocab_size)

    def forward(self, x):
        """
        param x : (long tensor) token ids of size (batch_size, sequence_length)
        returns : raw logits of size (batch_size, sequence_length, vocab_size)
        """
        B, S = x.shape
        if S > self.max_seq_len:
            raise ValueError(f"sequence length {S} exceeds max_seq_len={self.max_seq_len}")

        positions = torch.arange(S, device=x.device)
        h = self.token_embedding(x) + self.position_embedding(positions)   # (B, S, D)
        for layer in self.layers:
            h = layer(h)
        return self.output(self.norm(h))                                    # (B, S, vocab_size)


def save_checkpoint(model, path, **extra):
    """Save the weights together with the constructor arguments needed to rebuild the model.
    `extra` (e.g. validation loss, training step) is stored alongside for bookkeeping."""
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild a GPTModel from a file written by save_checkpoint. Returns the model in eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GPTModel(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
