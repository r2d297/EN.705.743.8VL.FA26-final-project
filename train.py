"""Train the FP32 GPT models that the quantization experiments start from.

The three model sizes of experiment E5 share one recipe (same data, tokenizer, batch size,
token budget, optimizer and schedule) and differ only in depth and width. Each run keeps the
checkpoint with the lowest validation loss, so a larger model that starts to overfit is taken
at its best point and not at its last step.

The loop itself is the Assignment 6 training loop: next-token cross-entropy on rows of
seq_len + 1 token ids, AdamW, gradient clipping and the course's cosine-with-warmup schedule.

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

ROOT = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
TRAIN_LOG_DIR = os.path.join(ROOT, "results", "training")

# d_model / heads / layers of the three sizes; "medium" is the baseline model of E1-E4
MODEL_SIZES = {
    "small": dict(d_model=128, n_heads=8, layers=2),
    "medium": dict(d_model=256, n_heads=8, layers=4),
    "large": dict(d_model=384, n_heads=8, layers=6),
}

# the shared training recipe
RECIPE = dict(
    vocab_size=2000,
    seq_len=256,
    batch_size=64,
    token_budget=100_000_000,   # input tokens processed (about four passes over the training books)
    peak_lr=6e-4,
    warmup_steps=300,
    weight_decay=0.01,
    grad_clip=1.0,
    dropout=0.1,
    eval_every=250,             # steps between validation passes / checkpoint decisions
    seed=0,
)


def pick_device():
    """CUDA if present, otherwise Apple MPS, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_output_dirs(checkpoint_dir, log_dir):
    """Redirect checkpoints and training logs (main.py --quick keeps its throw-away models in
    results_quick/ so that a smoke test can never overwrite the real checkpoints)."""
    global CHECKPOINT_DIR, TRAIN_LOG_DIR
    CHECKPOINT_DIR, TRAIN_LOG_DIR = checkpoint_dir, log_dir


def checkpoint_path(size):
    return os.path.join(CHECKPOINT_DIR, f"gpt_{size}.pt")


def cosine_with_warmup_lr_scheduler(opt, total_steps, warmup_steps):
    """The learning-rate schedule provided with Assignment 6: linear warmup to the peak, then a
    cosine decay to 10% of the peak. Call scheduler.step() once per optimizer step."""
    def thunk(stepnum):
        if stepnum <= warmup_steps:
            prog = float(stepnum) / float(warmup_steps)
            lrmult = 0.00001 + prog
        else:
            steps_after_peak = stepnum - warmup_steps
            tail_steps = total_steps - warmup_steps
            prog = float(steps_after_peak) / float(tail_steps)
            lrmult = ((np.cos(3.141592 * prog) + 1.0) * 0.5) * 0.9 + 0.1
        return max(lrmult, 0.1)
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=thunk)


@torch.no_grad()
def mean_loss(model, rows, device, batch_size=128):
    """Mean next-token cross-entropy (nats per token) of `model` on packed rows."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for start in range(0, len(rows), batch_size):
        batch = torch.from_numpy(rows[start:start + batch_size].astype(np.int64)).to(device)
        logits = model(batch[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), batch[:, 1:], reduction="sum")
        total += loss.item()
        count += batch[:, 1:].numel()
    model.train(was_training)
    return total / count


def train_model(size, device=None, recipe=None, log_every=50):
    """Train one model size and save its best checkpoint to checkpoints/gpt_<size>.pt.

    param size   : a key of MODEL_SIZES
    param device : torch device (default: pick_device())
    param recipe : overrides for RECIPE, e.g. a smaller token_budget for a smoke test
    returns a summary dictionary (also written to results/training/<size>_summary.json)
    """
    cfg = {**RECIPE, **(recipe or {})}
    device = device or pick_device()
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(TRAIN_LOG_DIR, exist_ok=True)

    torch.manual_seed(cfg["seed"])
    model = GPTModel(vocab_size=cfg["vocab_size"], max_seq_len=cfg["seq_len"], dropout=cfg["dropout"],
                     **MODEL_SIZES[size]).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    train_rows = data.load_split("train")
    val_rows = data.load_split("val")
    seq_len, batch_size = cfg["seq_len"], cfg["batch_size"]
    assert train_rows.shape[1] == seq_len + 1 and int(train_rows.max()) < cfg["vocab_size"]
    tokens_per_step = batch_size * seq_len
    total_steps = cfg["token_budget"] // tokens_per_step
    steps_per_epoch = len(train_rows) // batch_size
    print(f"[train:{size}] {n_params:,} parameters on {device}; {total_steps:,} steps of "
          f"{tokens_per_step:,} tokens = {total_steps / steps_per_epoch:.2f} epochs")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["peak_lr"], weight_decay=cfg["weight_decay"])
    scheduler = cosine_with_warmup_lr_scheduler(opt, total_steps, cfg["warmup_steps"])
    rng = np.random.default_rng(cfg["seed"])          # row order, reshuffled every epoch

    log = []                                          # (step, tokens, train_loss, lr, val_loss or "")
    best_val, best_step = float("inf"), 0
    recent = []
    t0 = time.time()
    model.train()
    order = rng.permutation(len(train_rows))
    cursor = 0
    for step in range(1, total_steps + 1):
        if cursor + batch_size > len(order):          # start a new epoch
            order = rng.permutation(len(train_rows))
            cursor = 0
        index = np.sort(order[cursor:cursor + batch_size])
        cursor += batch_size
        batch = torch.from_numpy(train_rows[index].astype(np.int64)).to(device)
        inputs, targets = batch[:, :-1], batch[:, 1:]  # targets are the inputs shifted by one

        opt.zero_grad()
        logits = model(inputs)
        # cross_entropy wants the class dimension second: (B, V, S) against targets (B, S)
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        lr_now = opt.param_groups[0]["lr"]
        opt.step()
        scheduler.step()

        recent.append(loss.item())
        val_loss = ""
        if step % cfg["eval_every"] == 0 or step == total_steps:
            val_loss = mean_loss(model, val_rows, device)
            if val_loss < best_val:
                best_val, best_step = val_loss, step
                save_checkpoint(model, checkpoint_path(size), size=size, step=step, val_loss=val_loss,
                                tokens_seen=step * tokens_per_step)
        if step % log_every == 0 or val_loss != "":
            log.append((step, step * tokens_per_step, float(np.mean(recent)), lr_now, val_loss))
            recent = []
            if val_loss != "":
                elapsed = time.time() - t0
                print(f"[train:{size}] step {step:>5}/{total_steps}  train {log[-1][2]:.4f}  "
                      f"val {val_loss:.4f}  best {best_val:.4f}@{best_step}  lr {lr_now:.1e}  "
                      f"{step * tokens_per_step / elapsed / 1000:.0f}k tok/s  {elapsed / 60:.1f} min",
                      flush=True)

    duration = time.time() - t0
    with open(os.path.join(TRAIN_LOG_DIR, f"{size}_log.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "tokens", "train_loss", "lr", "val_loss"])
        writer.writerows(log)
    summary = dict(size=size, parameters=n_params, **MODEL_SIZES[size], recipe=cfg, device=str(device),
                   torch_version=torch.__version__, total_steps=total_steps,
                   epochs=total_steps / steps_per_epoch, duration_min=duration / 60,
                   best_val_loss=best_val, best_step=best_step, final_val_loss=log[-1][4],
                   final_train_loss=log[-1][2])
    with open(os.path.join(TRAIN_LOG_DIR, f"{size}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[train:{size}] done in {duration / 60:.1f} min; best validation loss {best_val:.4f} "
          f"at step {best_step} -> {checkpoint_path(size)}")
    return summary


if __name__ == "__main__":
    data.prepare_booksum()
    for name in sys.argv[1:] or list(MODEL_SIZES):
        train_model(name)
