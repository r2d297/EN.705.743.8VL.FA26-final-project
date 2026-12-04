"""Metrics: everything the experiments measure about a (quantized) model.

    evaluate()                 held-out perplexity, plus agreement with the FP32 model
                               (top-1 match rate and KL divergence) on the same tokens
    relative_ppl_interval()    paired bootstrap interval for the relative perplexity change,
                               test windows resampled
    relative_ppl_book_interval()  the same interval with whole test books resampled
    generate_greedy()          the deterministic generation loop behind the two runtime metrics
    generation_speed()         tokens per second while generating from a fixed prompt
    peak_inference_memory()    peak allocated tensor memory while generating
    sample_text()              a seeded sample for the qualitative comparison

How it fits into the project: experiments.py is the only caller. Every result row of E1-E6
comes from evaluate() followed by relative_ppl_interval() (experiments.quality_row for our own
models, the same two calls inline for GPT-2 in E6). quality_row() also calls
relative_ppl_book_interval(); E6 does not, because its test text is not divided into books.
generation_speed() is used in E1 and E5,
peak_inference_memory() and sample_text() in E1 only. The stored size of a model, the other
quantity the study reports, is not measured here: quant.storage_report() counts it, and
peak_inference_memory() takes its static part from that count.

Two kinds of measurement are kept apart:
  * quality (perplexity, top-1 agreement, KL) is computed on held-out windows with teacher
    forcing, i.e. the model always reads the true previous tokens of the text;
  * runtime cost (speed, memory) is measured while the model generates from its own output.

No function here branches on the weight format. A quantized model is called through the same
forward interface as the FP32 model, so every metric is computed in the same way for both.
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

    Perplexity is exp(mean negative log-likelihood per token). The model reads the seq_len
    inputs of a window and is charged -log p(true next token) at each of the seq_len positions.
    Every window is scored on its own, so its first tokens are predicted from a short context;
    this is the same for every model that is compared.

    param model      : the model under test (FP32 or quantized), already on `device`; it is
                       switched to eval mode here
    param rows       : integer array (n_windows, seq_len + 1), uint16 for the BookSum splits and
                       int32 for WikiText-2 (E6); each row is one non-overlapping window of
                       held-out text (seq_len inputs, seq_len shifted targets). At least one
                       window is needed: with none, torch.cat raises an error.
    param device     : torch device the batches are moved to, i.e. where the model(s) live
    param reference  : optional FP32 model, on `device`. If given, it is switched to eval mode
                       as well, the two models are run on the same batches and their
                       next-token distributions are compared position by position.
    param batch_size : windows per forward pass (E6 uses 4 for GPT-2's 1024-token windows)
    param forward    : optional function (model, input_ids) -> logits (B, S, V), for models whose
                       forward does not return a plain logits tensor (the Hugging Face GPT-2
                       in E6). It is used for `model` and for `reference`.

    returns a dict with
        nll_per_window  float64 array (n_windows,), summed negative log-likelihood (nats) of
                        the seq_len targets of each window. Kept per window because
                        relative_ppl_interval() resamples whole windows.
        tokens          number of predicted tokens, n_windows * seq_len
        loss, ppl       mean NLL per token in nats, averaged over all predicted tokens of all
                        windows, and its exponential, the held-out perplexity (lower is better)
    and, only when `reference` is given,
        top1_agreement  fraction (0 to 1) of the predicted positions where the argmax token
                        equals the reference's. It compares the two models with each other,
                        not with the true next token, so it is not an accuracy.
        kl              mean KL(reference || model) per position, in nats; at one position the
                        sum over the vocabulary of p_ref * (log p_ref - log p_model). It is
                        the NLL per token the model would have in excess of the FP32 model's
                        own if the next tokens were drawn from the FP32 distribution, and 0
                        when the two distributions are identical. Unlike perplexity it uses
                        the whole distribution and does not depend on the true next token.
    """
    forward = forward or (lambda m, ids: m(ids))
    model.eval()
    if reference is not None:
        reference.eval()        # dropout in the reference would distort agreement and KL
    nll_windows = []
    agree, kl_sum, n_tokens = 0, 0.0, 0
    for start in range(0, len(rows), batch_size):
        # The rows are stored as small integers to save space; PyTorch does not accept uint16
        # tensors as indices, so every batch is converted to int64. batch: (B, S + 1), where
        # B can be smaller than batch_size for the last batch.
        batch = torch.from_numpy(rows[start:start + batch_size].astype(np.int64)).to(device)
        # next-token prediction: the output at input position t is scored against token t + 1
        # of the row, so inputs and targets are the same window shifted by one, both (B, S)
        inputs, targets = batch[:, :-1], batch[:, 1:]
        # log_softmax works directly on the logits and stays finite where log(softmax(.))
        # would underflow to log(0) for a very unlikely token
        logp = torch.log_softmax(forward(model, inputs), dim=-1)                 # (B, S, V)
        # the log-probability of the true next token at every position
        nll = -logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)                # (B, S)
        # Sum over the S positions of each window on the device, in float32, then keep the
        # (B,) window sums as float64 on the CPU. Adding up the losses of the whole test set in
        # float32 would cost digits that matter when two models are almost identical, and a
        # float64 tensor cannot live on an MPS device.
        nll_windows.append(nll.sum(dim=1).cpu().double())
        n_tokens += targets.numel()
        if reference is not None:
            # The FP32 model reads the same inputs, so any difference between the two
            # distributions at a position comes from the weights alone. ref_logp: (B, S, V)
            ref_logp = torch.log_softmax(forward(reference, inputs), dim=-1)
            # each model's most likely next token, (B, S), compared position by position
            agree += (logp.argmax(-1) == ref_logp.argmax(-1)).sum().item()
            # p_ref * (log p_ref - log p_model), summed over the vocabulary and over all
            # positions of the batch; the division by the number of positions follows the loop
            kl_sum += (ref_logp.exp() * (ref_logp - logp)).sum().item()

    nll_per_window = torch.cat(nll_windows).numpy()
    # Token-level average: total NLL over total predicted tokens. All windows have the same
    # length, so this is also the mean of the per-window averages.
    loss = nll_per_window.sum() / n_tokens
    result = dict(nll_per_window=nll_per_window, tokens=n_tokens, loss=float(loss), ppl=float(np.exp(loss)))
    if reference is not None:
        result["top1_agreement"] = agree / n_tokens
        # A KL divergence cannot be negative, but when the two models are (almost) identical
        # the float32 terms can add up to a value just below zero; that is clamped to 0.
        result["kl"] = max(kl_sum / n_tokens, 0.0)
    return result


def relative_ppl_interval(nll_model, nll_reference, tokens_per_window, n_boot=2000, seed=0):
    """Relative perplexity change PPL_model / PPL_reference - 1 with a 95% bootstrap interval.

    Both models were scored on the same windows, so the comparison is paired: windows are
    resampled with replacement and the per-window NLL *difference* is averaged. This removes
    the (large) window-to-window variation in difficulty that both models share and leaves
    only the uncertainty of the difference itself.

    Why the mean difference gives the perplexity ratio: let d_i be the per-token NLL difference
    of window i. All windows are equally long, so mean(d_i) = loss_model - loss_reference and
    exp(mean(d_i)) = PPL_model / PPL_reference.

    Why windows are resampled and not tokens: the tokens of a window belong to one passage and
    are predicted from overlapping contexts, so their losses are correlated. Treating them as
    independent draws would make the interval too narrow. Whole windows are also the unit the
    test set is built from (data.spread_subset). The interval therefore describes the variation
    between windows of the test books only; it does not cover other books or another training
    run. relative_ppl_book_interval() is the companion that resamples whole books.

    param nll_model         : float array (n_windows,), summed NLL in nats of each window for
                              the model under test (evaluate()["nll_per_window"])
    param nll_reference     : the same for the FP32 model: same windows, same order
    param tokens_per_window : predicted tokens per window (seq_len), the same for every window
    param n_boot            : number of bootstrap resamples
    param seed              : seed of the resampling; fixed, so a rerun gives the same interval

    returns (rel, low, high): the estimate on the original windows, and the 2.5th and 97.5th
    percentiles of the resampled estimates (percentile bootstrap). All three are fractions:
    0.01 means the perplexity is 1% higher than the reference's, a negative value means lower.
    """
    # per-token NLL difference of each window, (n_windows,)
    diff = (nll_model - nll_reference) / tokens_per_window
    rng = np.random.default_rng(seed)
    # One row of `index` is one bootstrap replicate: n_windows window numbers drawn with
    # replacement, (n_boot, n_windows). Indexing the difference with it selects the same
    # windows for both models, which is what keeps the resampling paired.
    index = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    # Mean over the windows of each replicate -> (n_boot,), then exp(x) - 1. expm1 evaluates
    # that without the cancellation of exp(x) - 1 for a tiny x, i.e. for a model that is
    # almost identical to its reference.
    boot = np.expm1(diff[index].mean(axis=1))
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(np.expm1(diff.mean())), float(low), float(high)


def relative_ppl_book_interval(nll_model, nll_reference, tokens_per_window, book_of_window,
                               n_boot=100_000, seed=0):
    """95% bootstrap interval of PPL_model / PPL_reference - 1 with whole books resampled.

    A sensitivity check for relative_ppl_interval(). That function treats the test windows as
    independent draws. Windows cut from one book are not: they share an author, a vocabulary
    and a style, and the cost of quantization differs from book to book. Here the unit that is
    drawn with replacement is the book, and a drawn book brings all of its windows along
    (a cluster bootstrap). The interval then also contains the book-to-book variation and
    answers a wider question: how far could the change move if the test set held other books
    of this kind?

    What it still does not cover: both models are fixed, so the variation between training
    runs is not in it, and the test books are a small sample (17 in the full run), which makes
    a percentile interval rough and, if anything, too narrow. The point estimate is the one
    returned by relative_ppl_interval(); only the interval differs.

    How a replicate is computed: for the drawn books, the summed NLL difference over all their
    windows is divided by the number of tokens in those windows. Books contribute different
    numbers of windows, so this ratio of sums is used and not the mean of per-book averages;
    it is the same token-level average as the point estimate, taken over the drawn books.

    param nll_model         : float array (n_windows,), summed NLL in nats of each window for
                              the model under test (evaluate()["nll_per_window"])
    param nll_reference     : the same for the FP32 model: same windows, same order
    param tokens_per_window : predicted tokens per window (seq_len), the same for every window
    param book_of_window    : array (n_windows,), an identifier of the book each window was cut
                              from (data.book_of_row); any values, equal means same book
    param n_boot            : number of bootstrap resamples. Far more than for the window
                              interval: with few books the end points of the interval still
                              move in the second printed decimal at 2,000 resamples (measured
                              on the baseline), and a resample costs almost nothing here,
                              because it draws n_books numbers and not n_windows
    param seed              : seed of the resampling; fixed, so a rerun gives the same interval

    returns (low, high): the 2.5th and 97.5th percentiles of the resampled estimates, as
    fractions like the values of relative_ppl_interval().
    """
    # `inverse` numbers the books 0 .. n_books - 1 in the order of np.unique, (n_windows,)
    books, inverse = np.unique(np.asarray(book_of_window), return_inverse=True)
    # per book: the summed NLL difference of its windows, and how many windows it has
    diff_per_book = np.bincount(inverse, weights=np.asarray(nll_model) - np.asarray(nll_reference))
    windows_per_book = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    # one row = one replicate: n_books book numbers drawn with replacement, (n_boot, n_books)
    index = rng.integers(0, len(books), size=(n_boot, len(books)))
    # NLL difference per token over the drawn books, (n_boot,), then exp(x) - 1 as above
    per_token = diff_per_book[index].sum(axis=1) / (windows_per_book[index].sum(axis=1) * tokens_per_window)
    low, high = np.percentile(np.expm1(per_token), [2.5, 97.5])
    return float(low), float(high)


# ------------------------------------------------------------------------------ generation

@torch.no_grad()
def generate_greedy(model, prompt_ids, n_new, device):
    """Greedy generation as in our assignments: no KV cache, so every new token is one full
    forward pass over the (growing) context, cropped to the model's context length. Greedy
    decoding keeps the token sequence identical across runs, which makes timings comparable.

    param model      : a GPTModel or a quantized copy of one, on `device` and in eval mode
    param prompt_ids : sequence of token ids that starts the context (it is not modified)
    param n_new      : number of tokens to generate
    param device     : torch device the context tensor is created on
    returns the prompt ids followed by the n_new generated ids, as a list of ints
    """
    ids = list(prompt_ids)
    for _ in range(n_new):
        # the most recent ids as a batch of one, (1, S) with S <= max_seq_len: the position
        # embedding table has max_seq_len rows and GPTModel rejects longer inputs
        context = torch.tensor([ids[-model.max_seq_len:]], dtype=torch.long, device=device)
        # logits (1, S, V) -> the V logits after the last token -> the most likely next token.
        # int() brings the result to the CPU, which waits until the forward pass has finished.
        ids.append(int(model(context)[0, -1].argmax()))
    return ids


def generation_speed(model, prompt_ids, n_new, device, repeats=5):
    """Median tokens per second over `repeats` timed generations (after one warm-up run).

    What is timed is this implementation end to end: n_new forward passes over a context that
    grows by one token per step (see generate_greedy). A quantized model converts its weight
    matrices back to FP32 inside every forward pass (quant/layers.py), and that conversion is
    part of the measured time. The number therefore describes these layers as written, not a
    runtime that computes on the integer codes directly.

    The amount of work depends on the prompt length and n_new, not on which tokens are
    produced, so two models are timed on the same workload even when their outputs differ.

    param model      : the model to time; moved to `device` in place and switched to eval mode
    param prompt_ids : token ids of the prompt (the experiments use the first 64 tokens of the
                       first test window, see experiments.Context)
    param n_new      : tokens generated in each timed run
    param device     : torch device to run on
    param repeats    : number of timed runs
    returns generated tokens per second of wall-clock time; the prompt tokens are not counted.
    The median is reported because one run slowed down by another process barely moves it.
    """
    model = model.to(device).eval()
    # Untimed warm-up of at most 8 tokens: the first forward passes on a device include
    # one-time costs that are not part of the steady-state speed.
    generate_greedy(model, prompt_ids, min(n_new, 8), device)
    rates = []
    for _ in range(repeats):
        # MPS executes asynchronously: wait for anything still queued, so that it is not
        # charged to the run that is about to be timed
        if device.type == "mps":
            torch.mps.synchronize()
        # No synchronize is needed before the second clock reading: every generation step ends
        # with int(), which blocks until that step's result exists.
        t0 = time.perf_counter()
        generate_greedy(model, prompt_ids, n_new, device)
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

    The static part is counted from the state_dict and not traced, because the weights exist
    before the profile starts and the profiler never sees their allocation. For a quantized
    model it is the compact storage (codes and scales, plus whatever stays in FP32, such as
    biases and LayerNorm), so the two terms separate the size of the format at rest from the
    memory that dequantizing needs at run time. Other short-lived intermediates of the
    conversion (for example the unpacked int8 codes of an INT4 matrix) are traced like any
    other tensor and are part of the transient peak.

    param model      : the model to measure; moved to the CPU in place and switched to eval
                       mode. The CPU is used because its allocator is the one traced here.
    param prompt_ids : token ids of the prompt
    param n_new      : tokens generated inside the profiled region

    returns dict(static_bytes, transient_peak_bytes, peak_bytes), all in bytes, with
    peak_bytes = static_bytes + transient_peak_bytes
    """
    model = model.to("cpu").eval()
    device = torch.device("cpu")
    # warm-up of two tokens outside the profile, so that the traced region starts from a model
    # that has already run
    generate_greedy(model, prompt_ids, 2, device)
    # profile_memory=True makes the profiler record a "[memory]" event for every tensor
    # allocation and release, with the signed number of bytes
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        generate_greedy(model, prompt_ids, n_new, device)
    # Keep the memory events only, as (start time in ns, signed bytes), sorted by time so that
    # the loop below replays them in the order in which they happened.
    events = sorted((e.start_ns(), e.nbytes()) for e in prof.profiler.kineto_results.events()
                    if e.name() == "[memory]")
    # `current` is the net number of bytes allocated since the profile started (the weights,
    # allocated earlier, are not in it) and `peak` is its highest value
    current = peak = 0
    for _, nbytes in events:                                         # + allocation, - release
        current += nbytes
        peak = max(peak, current)
    # bytes of every tensor in the state_dict, i.e. of all parameters and buffers
    static = storage_report(model)["total_bytes"]
    return dict(static_bytes=static, transient_peak_bytes=peak, peak_bytes=static + peak)


@torch.no_grad()
def sample_text(model, tokenizer, prompt, n_new=60, seed=0, temperature=0.8, top_k=40):
    """Sample a continuation with the Assignment 7 sampler on the CPU. The NumPy seed is fixed,
    so two models produce the same text until their next-token distributions differ enough to
    change a sampled token.

    Unlike generate_greedy this draws each token at random from the model's distribution.
    Experiment E1 uses it for the side-by-side samples of every precision (samples.md).

    param model       : a GPTModel or a quantized copy of one; moved to the CPU in place and
                        switched to eval mode
    param tokenizer   : the BPE tokenizer of the project (data.load_tokenizer()); encodes the
                        prompt and decodes the result
    param prompt      : the text to continue
    param n_new       : number of tokens to sample
    param seed        : seed of NumPy's global random generator, which the sampler draws from
    param temperature : the logits are divided by it before the softmax; below 1 the
                        distribution gets sharper
    param top_k       : only the k most likely tokens can be sampled
    returns the decoded text, prompt included
    """
    model = model.to("cpu").eval()
    sampler = Sampler(top_k=top_k, temperature=temperature)
    # The sampler draws with np.random.choice, i.e. from NumPy's global generator. Reseeding
    # it here gives every model the same stream of random numbers for the same prompt.
    np.random.seed(seed)
    ids = tokenizer.encode(prompt)
    for _ in range(n_new):
        # same context handling as generate_greedy: (1, S) with S <= max_seq_len
        context = torch.tensor([ids[-model.max_seq_len:]], dtype=torch.long)
        # the V logits after the last token, as a float64 NumPy vector: the sampler is NumPy code
        logits = model(context)[0, -1].double().numpy()
        # The ids so far are passed for the sampler's repetition penalties, which are left at
        # their neutral default here, so only temperature and top-k shape the distribution.
        ids.append(int(sampler(logits, np.asarray(ids))))
    return tokenizer.decode(ids)
