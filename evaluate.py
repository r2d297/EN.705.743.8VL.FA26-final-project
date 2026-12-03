"""Metrics: everything the experiments measure about a (quantized) model.

    evaluate()                 held-out perplexity, plus agreement with the FP32 model
                               (top-1 match rate and KL divergence) on the same tokens
    relative_ppl_interval()    paired bootstrap interval for the relative perplexity change
    generation_speed()         tokens per second while generating from a fixed prompt
    peak_inference_memory()    peak allocated tensor memory while generating
    sample_text()              a seeded sample for the qualitative comparison
"""

import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from gpt.sampler import Sampler
from quant import storage_report


@torch.no_grad()
def evaluate(model, rows, device, reference=None, batch_size=64, forward=None):
    """Score a model on packed rows of token ids.

    param model     : the model under test (FP32 or quantized), already on `device`
    param rows      : uint16 array (n_windows, seq_len + 1); each row is one non-overlapping
                      window of held-out text (seq_len inputs, seq_len shifted targets)
    param reference : optional FP32 model. If given, the two models are run on the same batches
                      and their next-token distributions are compared position by position.
    param forward   : optional function (model, input_ids) -> logits, for models whose forward
                      does not return a plain logits tensor (the Hugging Face GPT-2 in E6)

    returns a dict with
        nll_per_window  float64 array, summed negative log-likelihood (nats) of each window
        tokens          number of predicted tokens
        loss, ppl       mean NLL per token and its exponential, the held-out perplexity
        top1_agreement  fraction of positions where the argmax token equals the reference's
        kl              mean KL(reference || model) per position, in nats
    """
    forward = forward or (lambda m, ids: m(ids))
    model.eval()
    nll_windows = []
    agree, kl_sum, n_tokens = 0, 0.0, 0
    for start in range(0, len(rows), batch_size):
        batch = torch.from_numpy(rows[start:start + batch_size].astype(np.int64)).to(device)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        logp = torch.log_softmax(forward(model, inputs), dim=-1)                 # (B, S, V)
        nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)                # (B, S)
        nll_windows.append(nll.sum(dim=1).cpu().double())
        n_tokens += targets.numel()
        if reference is not None:
            ref_logp = torch.log_softmax(forward(reference, inputs), dim=-1)
            agree += (logp.argmax(-1) == ref_logp.argmax(-1)).sum().item()
            kl_sum += (ref_logp.exp() * (ref_logp - logp)).sum().item()

    nll_per_window = torch.cat(nll_windows).numpy()
    loss = nll_per_window.sum() / n_tokens
    result = dict(nll_per_window=nll_per_window, tokens=n_tokens, loss=float(loss), ppl=float(np.exp(loss)))
    if reference is not None:
        result["top1_agreement"] = agree / n_tokens
        result["kl"] = max(kl_sum / n_tokens, 0.0)    # tiny negatives are float32 round-off
    return result


def relative_ppl_interval(nll_model, nll_reference, tokens_per_window, n_boot=2000, seed=0):
    """Relative perplexity change PPL_model / PPL_reference - 1 with a 95% bootstrap interval.

    Both models were scored on the same windows, so the comparison is paired: windows are
    resampled with replacement and the per-window NLL *difference* is averaged. This removes
    the (large) window-to-window variation in difficulty that both models share and leaves
    only the uncertainty of the difference itself.
    """
    diff = (nll_model - nll_reference) / tokens_per_window      # per-token NLL difference per window
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = np.expm1(diff[index].mean(axis=1))
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(np.expm1(diff.mean())), float(low), float(high)


# ------------------------------------------------------------------------------ generation

@torch.no_grad()
def generate_greedy(model, prompt_ids, n_new, device):
    """Greedy generation as in our assignments: no KV cache, so every new token is one full
    forward pass over the (growing) context, cropped to the model's context length. Greedy
    decoding keeps the token sequence identical across runs, which makes timings comparable."""
    ids = list(prompt_ids)
    for _ in range(n_new):
        context = torch.tensor([ids[-model.max_seq_len:]], dtype=torch.long, device=device)
        ids.append(int(model(context)[0, -1].argmax()))
    return ids


def generation_speed(model, prompt_ids, n_new, device, repeats=5):
    """Median tokens per second over `repeats` timed generations (after one warm-up run)."""
    model = model.to(device).eval()
    generate_greedy(model, prompt_ids, min(n_new, 8), device)       # warm-up (allocator, kernels)
    rates = []
    for _ in range(repeats):
        if device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        generate_greedy(model, prompt_ids, n_new, device)            # .argmax() -> int() syncs
        rates.append(n_new / (time.perf_counter() - t0))
    return float(np.median(rates))


def peak_inference_memory(model, prompt_ids, n_new):
    """Peak allocated tensor memory (bytes) while generating on the CPU.

    The proposal asks for allocated tensor memory, not total process memory (which is dominated
    by the Python interpreter and PyTorch itself). PyTorch's profiler reports every tensor
    allocation and release of the CPU allocator, so the peak is

        static bytes     everything the model stores (its state_dict), allocated beforehand
      + transient peak   the largest running sum of allocations minus releases during generation
                         (activations, attention scores and, for quantized models, the FP32
                         copy of whichever weight matrix is being dequantized at that moment).

    returns dict(static_bytes, transient_peak_bytes, peak_bytes)
    """
    model = model.to("cpu").eval()
    device = torch.device("cpu")
    generate_greedy(model, prompt_ids, 2, device)                    # warm-up outside the profile
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        generate_greedy(model, prompt_ids, n_new, device)
    events = sorted((e.start_ns(), e.nbytes()) for e in prof.profiler.kineto_results.events()
                    if e.name() == "[memory]")
    current = peak = 0
    for _, nbytes in events:                                         # + allocation, - release
        current += nbytes
        peak = max(peak, current)
    static = storage_report(model)["total_bytes"]
    return dict(static_bytes=static, transient_peak_bytes=peak, peak_bytes=static + peak)


@torch.no_grad()
def sample_text(model, tokenizer, prompt, n_new=60, seed=0, temperature=0.8, top_k=40):
    """Sample a continuation with the Assignment 7 sampler on the CPU. The NumPy seed is fixed,
    so two models produce the same text until their next-token distributions differ enough to
    change a sampled token."""
    model = model.to("cpu").eval()
    sampler = Sampler(top_k=top_k, temperature=temperature)
    np.random.seed(seed)
    ids = tokenizer.encode(prompt)
    for _ in range(n_new):
        context = torch.tensor([ids[-model.max_seq_len:]], dtype=torch.long)
        logits = model(context)[0, -1].double().numpy()
        ids.append(int(sampler(logits, np.asarray(ids))))
    return tokenizer.decode(ids)
