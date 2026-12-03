"""Train the FP32 GPT models that the quantization experiments start from.

The three model sizes of experiment E5 share one recipe (same data, tokenizer, batch size,
token budget, optimizer and schedule) and differ only in depth and width. Each run keeps the
checkpoint with the lowest validation loss, so a larger model that starts to overfit is taken
at its best point and not at its last step.

The loop itself is the Assignment 6 training loop: next-token cross-entropy on rows of
seq_len + 1 token ids, AdamW, gradient clipping and the course's cosine-with-warmup schedule.

Why one recipe for all sizes: E5 asks whether a model's size changes how much it loses when
its weights are quantized. That comparison is only fair if size is the one thing that differs
between the three FP32 models. With hyper-parameters tuned per size, a difference in
quantization loss could just as well come from the learning rate or the amount of data.
Nothing is retrained after quantization, so these checkpoints are the fixed starting point of
E1-E5 (E6 uses the pretrained GPT-2 instead).

Files written (directories can be redirected with set_output_dirs):
    checkpoints/gpt_<size>.pt               weights and constructor arguments at the lowest
                                            validation loss (read back with gpt.load_checkpoint)
    results/training/<size>_log.csv         training curve (drawn by plots.fig_training)
    results/training/<size>_summary.json    parameter count, recipe, best step and losses

Who uses this module:
    main.py          train_model() for every model size the selected experiments need (all of
                     MODEL_SIZES for E5, the baseline alone for E1-E4) that has no checkpoint
                     yet (found with checkpoint_path()), or has one but --retrain is given;
                     pick_device(); set_output_dirs() for --quick
    experiments.py   MODEL_SIZES (the sizes of E5) and checkpoint_path()

Run directly to train one or more sizes:   python train.py medium   (or: small medium large)
"""

import csv
import json
import os
import sys
import time

import numpy as np
import torch

import data
from gpt import GPTModel, save_checkpoint

# Default output locations, anchored at this file. Both are module globals that
# set_output_dirs() may replace, so they are always read at call time, never copied.
ROOT = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
TRAIN_LOG_DIR = os.path.join(ROOT, "results", "training")

# d_model / heads / layers of the three sizes; "medium" is the baseline model of E1-E4.
# Each entry is passed to GPTModel as keyword arguments. Depth and width grow together, while
# the number of heads stays at 8, so the width of one attention head (d_model / n_heads) is
# 16, 32 and 48.
MODEL_SIZES = {
    "small": dict(d_model=128, n_heads=8, layers=2),
    "medium": dict(d_model=256, n_heads=8, layers=4),
    "large": dict(d_model=384, n_heads=8, layers=6),
}

# the shared training recipe
#   vocab_size, seq_len   must match the rows built by data.prepare_booksum(); seq_len is both
#                         the number of inputs per row and the length of the position table
#   batch_size            rows per optimizer step, i.e. batch_size * seq_len input tokens
#   token_budget          length of the run. It is fixed in tokens and not in epochs or
#                         wall-clock time, so every size takes the same number of steps
#   peak_lr, warmup_steps the learning rate at the end of warmup and the length of the warmup
#                         (see cosine_with_warmup_lr_scheduler)
#   weight_decay          AdamW's decoupled weight decay
#   grad_clip             upper bound on the L2 norm of the whole gradient of one step
#   dropout               dropout probability in the blocks, active in training mode only
#   seed                  seeds the weight initialization, the dropout masks and the batch order
RECIPE = dict(
    vocab_size=2000,
    seq_len=256,
    batch_size=64,
    token_budget=100_000_000,   # input tokens processed (four to five passes over train.npy)
    peak_lr=6e-4,
    warmup_steps=300,
    weight_decay=0.01,
    grad_clip=1.0,
    dropout=0.1,
    eval_every=250,             # steps between validation passes / checkpoint decisions
    seed=0,
)


def pick_device():
    """CUDA if present, otherwise Apple MPS, otherwise CPU.

    returns a torch.device. It is the default device of train_model() and of main.py.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_output_dirs(checkpoint_dir, log_dir):
    """Redirect checkpoints and training logs (main.py --quick keeps its throw-away models in
    results_quick/ so that a smoke test can never overwrite the real checkpoints).

    param checkpoint_dir : directory for gpt_<size>.pt
    param log_dir        : directory for <size>_log.csv and <size>_summary.json

    The change also reaches code that did `from train import checkpoint_path` (experiments.py),
    because checkpoint_path() looks the directory up each time it is called.
    """
    global CHECKPOINT_DIR, TRAIN_LOG_DIR
    CHECKPOINT_DIR, TRAIN_LOG_DIR = checkpoint_dir, log_dir


def checkpoint_path(size):
    """Path of the checkpoint file of one model size.

    param size : a key of MODEL_SIZES
    returns <CHECKPOINT_DIR>/gpt_<size>.pt. train_model() writes this file; main.py tests its
    existence to decide whether a size must be trained, and experiments.py loads it.
    """
    return os.path.join(CHECKPOINT_DIR, f"gpt_{size}.pt")


def cosine_with_warmup_lr_scheduler(opt, total_steps, warmup_steps):
    """The learning-rate schedule provided with Assignment 6: linear warmup to the peak, then a
    cosine decay to 10% of the peak. Call scheduler.step() once per optimizer step.

    param opt          : the optimizer; the learning rate it was built with is the peak rate
    param total_steps  : optimizer steps in the whole run; the cosine ends there
    param warmup_steps : steps of the warmup; must be positive, since it is used as a divisor
    returns a torch LambdaLR scheduler; it multiplies the peak rate by a factor that rises
    from 0.1 to 1 during the warmup and falls back to 0.1 at total_steps

    The factor is never below 0.1, and that includes the warmup: a run starts at 10% of the
    peak, stays there for the first tenth of the warmup and follows the linear ramp from then
    on. Small steps at the start protect the randomly initialized model while the gradients
    are large and Adam's running averages are still built from a few steps; the slow decay
    afterwards lets the weights settle. If total_steps is not larger than warmup_steps (the
    --quick smoke test), the run ends inside the warmup and no update uses the peak rate.
    """
    def thunk(stepnum):
        """Factor applied to the peak rate after `stepnum` calls of scheduler.step()."""
        if stepnum <= warmup_steps:
            prog = float(stepnum) / float(warmup_steps)       # share of the warmup completed
            # the 0.00001 offset has no effect at the start, where the floor of 0.1 in the
            # return statement applies; at the end of the warmup the factor is 1.00001
            lrmult = 0.00001 + prog
        else:
            steps_after_peak = stepnum - warmup_steps
            tail_steps = total_steps - warmup_steps
            prog = float(steps_after_peak) / float(tail_steps)   # share of the decay completed
            # half a cosine period: (cos + 1) / 2 falls smoothly from 1 to 0 as prog goes from
            # 0 to 1; scaling by 0.9 and adding 0.1 maps that to the range from 1 down to 0.1
            lrmult = ((np.cos(3.141592 * prog) + 1.0) * 0.5) * 0.9 + 0.1
        return max(lrmult, 0.1)
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=thunk)


@torch.no_grad()
def mean_loss(model, rows, device, batch_size=128):
    """Mean next-token cross-entropy (nats per token) of `model` on packed rows.

    param model      : a GPTModel on `device`
    param rows       : integer array (n_rows, seq_len + 1) of token ids, e.g. data/val.npy
    param device     : torch device the batches are moved to
    param batch_size : rows per forward pass (no gradients are kept, so it can exceed the
                       training batch size)
    returns a float; its exponential is the perplexity on these rows

    The model is put in eval mode for the pass (dropout off) and returned to the mode it was
    in. Losses are summed over all tokens and divided once at the end, so a smaller last
    batch does not get more weight than its number of tokens.
    """
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(rows), batch_size):
        # batch is (B, S+1) int64 with B <= batch_size and S = seq_len
        batch = torch.from_numpy(rows[start:start + batch_size].astype(np.int64)).to(device)
        logits = model(batch[:, :-1])                 # inputs (B, S) -> logits (B, S, V)
        # targets batch[:, 1:] are (B, S); cross_entropy wants the class dimension second,
        # hence the transpose to (B, V, S)
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="sum")
        total += loss.item()
        count += batch[:, 1:].numel()
    model.train(was_training)
    return total / count


def train_model(size, device=None, recipe=None, log_every=50):
    """Train one model size and save its best checkpoint to checkpoints/gpt_<size>.pt.

    param size      : a key of MODEL_SIZES
    param device    : torch device (default: pick_device())
    param recipe    : dict of overrides for RECIPE, e.g. a smaller token_budget for a smoke
                      test; None uses RECIPE unchanged
    param log_every : steps between two entries of the training log (steps with a validation
                      pass are always logged)
    returns a summary dictionary (also written to results/training/<size>_summary.json, next
    to the training curve <size>_log.csv)

    The paths above are the defaults; set_output_dirs() redirects both directories.

    Training always runs for the whole token budget. Early stopping is applied through the
    checkpoint instead: the file is overwritten whenever a validation pass gives a new lowest
    loss, so at the end it holds the weights of the best validation step. The choice uses
    validation books only; the test books play no part in it.

    data.prepare_booksum() must have been run, because the rows are read from data/.
    """
    cfg = {**RECIPE, **(recipe or {})}                # entries of `recipe` take precedence
    device = device or pick_device()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(TRAIN_LOG_DIR, exist_ok=True)

    # fixes the weight initialization and the dropout masks (the batch order has its own
    # generator below)
    torch.manual_seed(cfg["seed"])
    # max_seq_len = seq_len: the position table has exactly one entry per input position of a
    # training row, so every position the model can use has been trained
    model = GPTModel(vocab_size=cfg["vocab_size"], max_seq_len=cfg["seq_len"], dropout=cfg["dropout"],
                     **MODEL_SIZES[size]).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_rows = data.load_split("train")             # uint16 (n_train_rows, seq_len + 1)
    val_rows = data.load_split("val")                 # uint16 (n_val_rows, seq_len + 1)
    seq_len, batch_size = cfg["seq_len"], cfg["batch_size"]
    # data/ may have been built with other settings: a wrong row width would train another
    # context length, and an id >= vocab_size would index past the embedding table
    # (only the training rows are checked; val.npy comes from the same prepare_booksum() run)
    assert train_rows.shape[1] == seq_len + 1 and int(train_rows.max()) < cfg["vocab_size"]
    # A row has seq_len + 1 ids but gives seq_len predictions, so the budget counts seq_len
    # tokens per row. steps_per_epoch (full batches per pass over the rows) is only used to
    # report the run length in epochs.
    tokens_per_step = batch_size * seq_len
    total_steps = cfg["token_budget"] // tokens_per_step
    steps_per_epoch = len(train_rows) // batch_size
    print(f"[train:{size}] {n_params:,} parameters on {device}; {total_steps:,} steps of "
          f"{tokens_per_step:,} tokens = {total_steps / steps_per_epoch:.2f} epochs")

    # one parameter group: the weight decay applies to every parameter of the model
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["peak_lr"], weight_decay=cfg["weight_decay"])
    scheduler = cosine_with_warmup_lr_scheduler(opt, total_steps, cfg["warmup_steps"])
    # A NumPy generator of its own, seeded like the model: the batch order does not depend on
    # the model, so all three sizes are trained on the same batches in the same order.
    rng = np.random.default_rng(cfg["seed"])          # row order, reshuffled every epoch

    log = []                                          # step, tokens, train_loss, lr, val_loss or ""
    best_val, best_step = float("inf"), 0
    # The best checkpoint so far is kept under a temporary name and only renamed when the run
    # has finished. main.py decides whether a model needs training by the presence of the
    # final file, so an interrupted run can never be mistaken for a trained model, and an
    # interrupted --retrain leaves the previous complete checkpoint in place.
    partial_path = checkpoint_path(size) + ".partial"
    recent = []                                       # training losses since the last log entry
    t0 = time.time()
    model.train()
    order = rng.permutation(len(train_rows))
    cursor = 0
    for step in range(1, total_steps + 1):
        # Rows are drawn without replacement: an epoch visits every row at most once. The
        # rows left over when fewer than batch_size remain are skipped, so all batches have
        # the same size; reshuffling makes them different rows in every epoch.
        if cursor + batch_size > len(order):          # start a new epoch
            order = rng.permutation(len(train_rows))
            cursor = 0
        # sorting changes only the order of the rows inside the batch, which the mean loss
        # does not depend on
        index = np.sort(order[cursor:cursor + batch_size])
        cursor += batch_size
        # uint16 on disk -> int64, which cross_entropy requires for its targets and which also
        # indexes the embedding table
        batch = torch.from_numpy(train_rows[index].astype(np.int64)).to(device)   # (B, S+1)
        # Both are (B, S). Position t of `inputs` is trained to predict row token t + 1; the
        # causal attention mask hides later tokens, so one forward pass trains all S positions.
        inputs, targets = batch[:, :-1], batch[:, 1:]

        opt.zero_grad()
        logits = model(inputs)                         # (B, S, V), V = vocab_size
        # cross_entropy wants the class dimension second: (B, V, S) against targets (B, S).
        # The result is the mean over all B * S positions, in nats per token.
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets)
        loss.backward()
        # If the L2 norm of the full gradient exceeds grad_clip, the gradient is scaled down to
        # that norm (its direction is kept), so one unusual batch cannot cause a huge update.
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        lr_now = opt.param_groups[0]["lr"]             # the rate this update uses; logged below
        opt.step()
        scheduler.step()                               # sets the rate of the next update

        recent.append(loss.item())
        val_loss = ""                                  # "" marks a step without validation
        # Validation every eval_every steps, and at the last step so the end of the run is
        # always a candidate. A new lowest validation loss replaces the checkpoint file.
        if step % cfg["eval_every"] == 0 or step == total_steps:
            val_loss = mean_loss(model, val_rows, device)
            if val_loss < best_val:
                best_val, best_step = val_loss, step
                save_checkpoint(model, partial_path, size=size, step=step, val_loss=val_loss,
                                tokens_seen=step * tokens_per_step)
        if step % log_every == 0 or val_loss != "":
            # The logged training loss is the mean over the batches since the previous entry,
            # measured with dropout on and while the weights were changing. The validation
            # loss is measured with dropout off on the weights of this step, so the two
            # columns are not computed under the same conditions.
            log.append((step, step * tokens_per_step, float(np.mean(recent)), lr_now, val_loss))
            recent = []
            if val_loss != "":
                elapsed = time.time() - t0
                print(f"[train:{size}] step {step:>5}/{total_steps}  train {log[-1][2]:.4f}  "
                      f"val {val_loss:.4f}  best {best_val:.4f}@{best_step}  lr {lr_now:.1e}  "
                      f"{step * tokens_per_step / elapsed / 1000:.0f}k tok/s  {elapsed / 60:.1f} min",
                      flush=True)

    duration = time.time() - t0
    # the curve that plots.fig_training draws (it uses the rows that have a val_loss)
    with open(os.path.join(TRAIN_LOG_DIR, f"{size}_log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "tokens", "train_loss", "lr", "val_loss"])
        writer.writerows(log)
    # The last step always has a validation pass, so log[-1] holds the final losses.
    # best_val_loss belongs to the saved checkpoint, final_val_loss to the last step; they
    # are equal only if the last step was also the best one.
    summary = dict(size=size, parameters=n_params, **MODEL_SIZES[size], recipe=cfg, device=str(device),
                   torch_version=torch.__version__, total_steps=total_steps,
                   epochs=total_steps / steps_per_epoch, duration_min=duration / 60,
                   best_val_loss=best_val, best_step=best_step, final_val_loss=log[-1][4],
                   final_train_loss=log[-1][2])
    with open(os.path.join(TRAIN_LOG_DIR, f"{size}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(partial_path, checkpoint_path(size))      # the run is complete: publish the model
    print(f"[train:{size}] done in {duration / 60:.1f} min; best validation loss {best_val:.4f} "
          f"at step {best_step} -> {checkpoint_path(size)}")
    return summary


if __name__ == "__main__":
    # sizes come from the command line; without arguments all three are trained in turn
    data.prepare_booksum()
    for name in sys.argv[1:] or list(MODEL_SIZES):
        train_model(name)
