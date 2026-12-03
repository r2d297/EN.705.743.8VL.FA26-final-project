"""The GPT model (Assignment 4) and the checkpoint format used by the project.

    TransformerDecoderBlock   one pre-norm block: attention and an MLP, each added to the
                              residual stream
    GPTModel                  embeddings -> blocks -> final LayerNorm -> output head (logits)
    save_checkpoint           weights plus the constructor arguments, in one file
    load_checkpoint           the inverse: rebuild the model from that file

train.py trains a GPTModel in FP32 and saves the checkpoint with the lowest validation loss;
experiments.py loads it back as the FP32 reference. quant/convert.py then deep-copies the
loaded model and replaces modules by attribute name (token_embedding, position_embedding,
layers[i].mha, layers[i].fc1, layers[i].fc2, output), and quant/calibrate.py attaches hooks to
layers[i].mha, its pre_o, layers[i].fc1, layers[i].fc2 and output. These names are therefore
the interface between the model and the quantizer. LayerNorm parameters and biases are never
quantized.

Shape symbols used in the comments: B batch size, S sequence length, D d_model, V vocab_size.
"""
import torch

from .embedding import CustomEmbedding
from .linear import CustomLinear
from .mha import CustomMHA


class TransformerDecoderBlock(torch.nn.Module):
    """One pre-norm transformer block (Assignment 4).

    Two sections, each wrapped in a residual connection:
      1) norm1 -> masked multi-head attention
      2) norm2 -> two-layer MLP (D -> 4D -> D, ReLU) -> dropout

    "Pre-norm" means that the LayerNorm sits at the input of each section, inside the residual
    branch: x + f(norm(x)). The residual stream x itself is only ever added to and never
    normalized, so every block reads from and writes to the same running sum.

    Per block the MLP holds 8 D^2 matrix weights (fc1 is 4D x D, fc2 is D x 4D) and the
    attention 4 D^2 (W_qkv is 3D x D, W_o is D x D).
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        """
        param d_model : (int) the size of the residual stream
        param n_heads : (int) the number of attention heads, evenly divides d_model
        param dropout : (float) dropout probability on the MLP output (active in training only)
        """
        super().__init__()
        self.norm1 = torch.nn.LayerNorm((d_model,))
        self.mha = CustomMHA(d_model, n_heads)

        self.norm2 = torch.nn.LayerNorm((d_model,))
        # fc1 widens each position's vector to 4D, the ReLU zeroes the negative part, and fc2
        # projects back to D so that the result can be added to the residual stream.
        self.fc1 = CustomLinear(d_model, 4 * d_model)
        self.act = torch.nn.ReLU()
        self.fc2 = CustomLinear(4 * d_model, d_model)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        """x and the returned tensor both have size (batch_size, sequence_length, d_model)."""
        # section 1: attention is the only step that moves information between positions
        x = x + self.mha(self.norm1(x))
        # section 2: the MLP transforms every position on its own. Dropout acts on this branch
        # only (the attention branch has none) and is the identity in eval mode, which is the
        # mode of every model the experiments evaluate.
        x = x + self.dropout(self.fc2(self.act(self.fc1(self.norm2(x)))))
        return x


class GPTModel(torch.nn.Module):
    """The GPT from Assignment 4: token + position embeddings, a stack of pre-norm decoder
    blocks, a final LayerNorm and a linear output head with one logit per vocabulary entry.

    Shapes through the forward pass:
        token ids                    (B, S)     integers in [0, V)
        token + position embedding   (B, S, D)  the initial residual stream
        each block                   (B, S, D)  adds its attention and MLP outputs to the stream
        final LayerNorm              (B, S, D)
        output head                  (B, S, V)  logits

    Because the attention is causal, the logits at position t depend only on tokens 0..t; they
    are the model's prediction for token t + 1.

    The output head has its own weight matrix: unlike in GPT-2, it is not tied to the token
    embedding. This is why "token_embedding" and "output_head" are separate components in
    quant/convert.py and can be quantized independently of each other.
    """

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
        # checked in forward; the generation loops in evaluate.py crop their context to it
        self.max_seq_len = max_seq_len

        # Two lookup tables with rows of length D: one row per token id and one row per
        # position index. Positions are learned and absolute, so there is no row for a position
        # beyond max_seq_len - 1; this is what limits the sequence length.
        self.token_embedding = CustomEmbedding(vocab_size, d_model)
        self.position_embedding = CustomEmbedding(max_seq_len, d_model)

        self.layers = torch.nn.ModuleList(
            [TransformerDecoderBlock(d_model, n_heads, dropout) for _ in range(layers)])

        # with pre-norm blocks the residual stream leaving the last block is never normalized,
        # so (as in GPT-2) a final LayerNorm is applied before the output layer
        self.norm = torch.nn.LayerNorm((d_model,))
        # output head: a (V, D) weight and a (V,) bias, one logit per vocabulary entry
        self.output = CustomLinear(d_model, vocab_size)

    def forward(self, x):
        """
        param x : (long tensor) token ids of size (batch_size, sequence_length)
        returns : raw logits of size (batch_size, sequence_length, vocab_size)

        raises ValueError if sequence_length exceeds max_seq_len. No softmax is applied here:
        the training loss (train.py), the perplexity evaluation (evaluate.py) and the sampler
        (gpt/sampler.py) each normalize the logits themselves.
        """
        B, S = x.shape
        if S > self.max_seq_len:
            raise ValueError(f"sequence length {S} exceeds max_seq_len={self.max_seq_len}")

        # position indices 0..S-1, shape (S,). Their (S, D) embeddings broadcast over the batch
        # axis when added to the (B, S, D) token embeddings.
        positions = torch.arange(S, device=x.device)
        h = self.token_embedding(x) + self.position_embedding(positions)   # (B, S, D)
        for layer in self.layers:
            h = layer(h)
        return self.output(self.norm(h))                                    # (B, S, vocab_size)


def save_checkpoint(model, path, **extra):
    """Save the weights together with the constructor arguments needed to rebuild the model.

    param model : a GPTModel; its `config` and its state_dict are written
    param path : the file to write (train.py uses checkpoints/gpt_<size>.pt)
    param extra : bookkeeping (train.py passes size, step, val_loss and tokens_seen), stored as
        additional entries of the same dictionary; load_checkpoint does not read them. The
        file is loaded with weights_only=True, so the values must be plain Python types or
        tensors.

    Storing the constructor arguments next to the weights makes the file self-describing: the
    three model sizes of the study are loaded by the same code without knowing their
    dimensions in advance.
    """
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


def load_checkpoint(path, device="cpu"):
    """Rebuild a GPTModel from a file written by save_checkpoint. Returns the model in eval mode.

    param path : the checkpoint file
    param device : the device the returned model is moved to
    returns : the FP32 GPTModel with the saved weights; eval mode disables its dropout
    """
    # map_location="cpu": the tensors are first restored on the CPU whatever device they were
    # saved from, so a checkpoint trained on a GPU also loads on a machine without one.
    # weights_only=True restricts unpickling to tensors and plain Python containers.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GPTModel(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
