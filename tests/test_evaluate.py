"""Unit tests of the quality metrics in evaluate.py.

Run from the project root:   python -m pytest tests -q

Every result row of E1-E5 comes from evaluate() (perplexity, top-1 agreement and KL divergence
against the FP32 model) followed by the two bootstrap intervals of the relative perplexity
change. The tests need neither the dataset nor a trained model.

evaluate() is tested with tiny stand-in models whose next-token distribution is known in
closed form (TableModel), so every expected value is computed by hand:

    perplexity is exp(mean NLL per predicted token): the vocabulary size for a uniform model
    the token that is scored is the NEXT token of the window, not the token that was read
    the mean is over tokens, whatever the batch size and the size of the last batch
    top-1 agreement compares the model with the reference model, not with the text
    KL is KL(reference || model), not the reverse, and 0 for identical models
    both models are switched to eval mode

The two intervals are tested on made-up per-window losses:

    the point estimate is PPL_model / PPL_reference - 1 on the original windows
    both intervals are paired: a difficulty shared by both models cancels
    the book-level interval weights a book by its number of windows
    it is much wider than the window-level one when the change differs strongly between
    books, and equal to it when every window is its own book
"""

import math
import os
import sys

import numpy as np
import torch

# make the project root importable when pytest is started from another directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate import evaluate, relative_ppl_book_interval, relative_ppl_interval

CPU = torch.device("cpu")


class TableModel(torch.nn.Module):
    """A stand-in language model: the logits at a position depend only on the token read there.

    param logits : tensor (vocab, vocab); row i holds the next-token logits after token i

    forward(input_ids) returns logits (B, S, vocab), the interface evaluate() expects. The
    dropout layer does nothing in eval mode; in train mode it would change the output, which
    is how the test of the eval switch can tell the two apart.
    """

    def __init__(self, logits):
        super().__init__()
        self.register_buffer("table", logits.float())
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, input_ids):
        return self.dropout(self.table[input_ids])


def constant_model(probabilities, vocab):
    """A TableModel that predicts the same distribution after every token.

    param probabilities : list of `vocab` probabilities that sum to 1
    """
    return TableModel(torch.log(torch.tensor(probabilities)).repeat(vocab, 1))


def test_uniform_model_has_perplexity_equal_to_the_vocabulary_size():
    """Equal logits give p = 1/V for every token, so the NLL is log V per token and the
    perplexity is V. The number of scored tokens is windows x (row length - 1): the last
    token of a row is only a target, the first only an input."""
    vocab, n_windows, seq_len = 7, 5, 6
    rows = np.random.default_rng(0).integers(0, vocab, size=(n_windows, seq_len + 1)).astype(np.uint16)
    result = evaluate(TableModel(torch.zeros(vocab, vocab)), rows, CPU, batch_size=2)
    assert result["tokens"] == n_windows * seq_len
    assert np.allclose(result["nll_per_window"], seq_len * math.log(vocab))
    assert math.isclose(result["loss"], math.log(vocab), rel_tol=1e-6)
    assert math.isclose(result["ppl"], vocab, rel_tol=1e-6)
    assert "top1_agreement" not in result and "kl" not in result       # no reference given


def test_the_scored_token_is_the_next_token_of_the_window():
    """A model that is certain the next token is (token read + 1) mod V.

    On rows that count upwards it is always right: NLL close to 0, perplexity close to 1. On
    rows that repeat one token it is always wrong and pays its full margin of 30 nats per
    token. Scoring the token that was read, or any other shift, would give the opposite.
    """
    vocab, seq_len = 9, 12
    logits = torch.zeros(vocab, vocab)
    logits[torch.arange(vocab), (torch.arange(vocab) + 1) % vocab] = 30.0
    model = TableModel(logits)
    counting = np.stack([(start + np.arange(seq_len + 1)) % vocab for start in range(4)]).astype(np.uint16)
    assert evaluate(model, counting, CPU)["ppl"] < 1.0001
    repeating = np.full((4, seq_len + 1), 3, dtype=np.uint16)
    assert math.isclose(evaluate(model, repeating, CPU)["loss"], 30.0, rel_tol=1e-4)


def test_loss_is_a_mean_over_tokens_whatever_the_batching():
    """nll_per_window and the loss equal a log-softmax computed by hand in numpy, and do not
    change with the batch size (5 windows in batches of 2 leave a last batch of 1).

    The windows differ a lot in difficulty, so a mean taken per batch, or a sum divided by
    the number of windows, would give another value.
    """
    vocab, n_windows, seq_len = 6, 5, 10
    rng = np.random.default_rng(1)
    table = rng.normal(0.0, 2.0, size=(vocab, vocab)).astype(np.float32)
    rows = rng.integers(0, vocab, size=(n_windows, seq_len + 1)).astype(np.uint16)
    log_p = table - np.log(np.exp(table.astype(np.float64)).sum(axis=1, keepdims=True))
    expected = np.array([-log_p[row[:-1], row[1:]].sum() for row in rows])        # (n_windows,)
    model = TableModel(torch.from_numpy(table))
    for batch_size in (1, 2, 64):
        result = evaluate(model, rows, CPU, batch_size=batch_size)
        # float64, as the docstring of evaluate() promises: the sums of a whole test set in
        # float32 would lose digits that matter when two models are almost identical
        assert result["nll_per_window"].dtype == np.float64
        assert np.allclose(result["nll_per_window"], expected, rtol=1e-5)
        assert math.isclose(result["loss"], expected.sum() / (n_windows * seq_len), rel_tol=1e-5)
        assert math.isclose(result["ppl"], math.exp(expected.sum() / (n_windows * seq_len)), rel_tol=1e-5)


def test_identical_models_agree_everywhere_and_have_zero_kl():
    """A model compared with a copy of itself: top-1 agreement 1 and KL 0."""
    vocab = 8
    table = torch.from_numpy(np.random.default_rng(2).normal(size=(vocab, vocab)))
    rows = np.random.default_rng(3).integers(0, vocab, size=(6, 11)).astype(np.uint16)
    result = evaluate(TableModel(table), rows, CPU, reference=TableModel(table.clone()), batch_size=4)
    assert result["top1_agreement"] == 1.0
    assert abs(result["kl"]) < 1e-7


def test_kl_and_agreement_are_means_over_all_positions_whatever_the_batching():
    """KL and top-1 agreement between two different random models equal the values computed
    by hand in numpy, for every batch size.

    Both quantities differ from position to position here (they depend on the token read), so
    a value taken from one batch only, a mean of batch means (the last batch is smaller) or a
    value taken at one position of each window would all give another number.
    """
    vocab, n_windows, seq_len = 6, 5, 10
    rng = np.random.default_rng(7)
    model_table = rng.normal(0.0, 1.5, size=(vocab, vocab)).astype(np.float32)
    reference_table = rng.normal(0.0, 1.5, size=(vocab, vocab)).astype(np.float32)
    rows = rng.integers(0, vocab, size=(n_windows, seq_len + 1)).astype(np.uint16)

    def log_softmax(table):
        table = table.astype(np.float64)
        return table - np.log(np.exp(table).sum(axis=1, keepdims=True))

    log_q, log_p = log_softmax(model_table), log_softmax(reference_table)
    kl_after_token = (np.exp(log_p) * (log_p - log_q)).sum(axis=1)              # (vocab,)
    agree_after_token = model_table.argmax(axis=1) == reference_table.argmax(axis=1)
    inputs = rows[:, :-1]
    expected_kl, expected_agreement = kl_after_token[inputs].mean(), agree_after_token[inputs].mean()
    assert kl_after_token.max() > 2 * kl_after_token.min()     # the KL really varies by position
    assert 0.0 < expected_agreement < 1.0
    for batch_size in (1, 2, 64):
        result = evaluate(TableModel(torch.from_numpy(model_table)), rows, CPU,
                          reference=TableModel(torch.from_numpy(reference_table)), batch_size=batch_size)
        assert math.isclose(result["kl"], expected_kl, rel_tol=1e-5)
        assert math.isclose(result["top1_agreement"], expected_agreement, rel_tol=1e-9)


def test_top1_agreement_is_measured_against_the_reference_not_the_text():
    """The reference always prefers token 0. The model prefers token 0 after reading token 2
    and token 1 after reading token 3, so the two agree exactly where the input is 2.

    The text contains only tokens 2 and 3: neither model ever predicts the true next token,
    so an accuracy against the text would be 0 for both.
    """
    vocab = 4
    reference = constant_model([0.7, 0.1, 0.1, 0.1], vocab)
    logits = torch.zeros(vocab, vocab)
    logits[2, 0] = 5.0      # after token 2: token 0, like the reference
    logits[3, 1] = 5.0      # after token 3: token 1, unlike the reference
    rows = np.random.default_rng(4).integers(2, 4, size=(7, 9)).astype(np.uint16)
    result = evaluate(TableModel(logits), rows, CPU, reference=reference, batch_size=3)
    assert 0.2 < (rows[:, :-1] == 2).mean() < 0.8           # the test is not trivially 0 or 1
    assert math.isclose(result["top1_agreement"], (rows[:, :-1] == 2).mean(), rel_tol=1e-9)


def test_kl_is_from_the_reference_to_the_model():
    """With constant distributions p (reference) and q (model) the KL per position is
    sum p * log(p / q), in nats. The reverse direction, sum q * log(q / p), is a clearly
    different number for these two distributions (0.55 against 0.75), so the test pins down
    the direction as well.

    Both distributions put most of their mass on token 0: the models agree on the most likely
    token at every position although their distributions differ, which is why the study
    reports KL next to top-1 agreement.
    """
    p, q = [0.9, 0.05, 0.05], [0.4, 0.3, 0.3]
    forward_kl = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    reverse_kl = sum(qi * math.log(qi / pi) for pi, qi in zip(p, q))
    assert abs(forward_kl - reverse_kl) > 0.15
    rows = np.random.default_rng(5).integers(0, 3, size=(4, 8)).astype(np.uint16)
    result = evaluate(constant_model(q, 3), rows, CPU, reference=constant_model(p, 3))
    assert math.isclose(result["kl"], forward_kl, rel_tol=1e-5)
    assert result["top1_agreement"] == 1.0


def test_evaluate_switches_both_models_to_eval_mode():
    """Models handed over in train mode are evaluated without dropout.

    TableModel applies dropout to its logits. Both models have constant, non-zero logits (1
    and 2), which is a uniform distribution. Left in train mode, dropout would zero half of the
    logits at random and double the rest: the model would no longer have perplexity V, and
    the two models would no longer have KL 0. (Logits of 0 would hide this: dropout leaves
    zeros unchanged.)
    """
    vocab = 5
    model = TableModel(torch.ones(vocab, vocab)).train()
    reference = TableModel(torch.full((vocab, vocab), 2.0)).train()
    rows = np.random.default_rng(6).integers(0, vocab, size=(3, 9)).astype(np.uint16)
    result = evaluate(model, rows, CPU, reference=reference)
    assert not model.training and not reference.training
    assert math.isclose(result["ppl"], vocab, rel_tol=1e-6) and abs(result["kl"]) < 1e-7


TOKENS = 8      # predicted tokens per window in these tests


def losses(n_windows, seed=0):
    """Summed NLL per window of a made-up reference model: positive and very uneven, like the
    difficulty of real windows."""
    return np.random.default_rng(seed).uniform(10.0, 60.0, size=n_windows)


def test_point_estimate_is_the_perplexity_ratio():
    """The first return value equals PPL_model / PPL_reference - 1 computed from total losses."""
    ref = losses(50)
    model = ref + np.random.default_rng(1).uniform(0.0, 2.0, size=50)
    rel, low, high = relative_ppl_interval(model, ref, TOKENS)
    ppl = lambda nll: np.exp(nll.sum() / (len(nll) * TOKENS))
    assert np.isclose(rel, ppl(model) / ppl(ref) - 1, rtol=1e-12)
    assert low <= rel <= high


def test_identical_models_give_exactly_zero():
    """A model that is its own reference has no change and an interval of zero width.

    This is the case of the FP32 rows of E1 and E5. It also shows that the window-to-window
    variation of the difficulty (large here) does not enter a paired interval.
    """
    ref = losses(40)
    assert relative_ppl_interval(ref, ref, TOKENS) == (0.0, 0.0, 0.0)
    assert relative_ppl_book_interval(ref, ref, TOKENS, np.arange(40) // 10) == (0.0, 0.0)


def test_a_constant_shift_has_no_uncertainty_whatever_the_book_sizes():
    """If every token costs the same extra NLL, every resample gives that same change.

    The books have 1, 5 and 30 windows. A replicate has to divide the summed difference of the
    drawn books by the number of tokens in them; dividing by a fixed number of tokens would
    make the result depend on which books were drawn.
    """
    books = np.repeat([0, 1, 2], [1, 5, 30])
    ref = losses(36)
    shift = 0.05                                              # nats per token
    model = ref + shift * TOKENS
    expected = np.expm1(shift)
    rel, low, high = relative_ppl_interval(model, ref, TOKENS)
    book_low, book_high = relative_ppl_book_interval(model, ref, TOKENS, books)
    for value in (rel, low, high, book_low, book_high):
        assert np.isclose(value, expected, rtol=1e-9)


def test_book_interval_matches_a_resampling_written_out_by_hand():
    """A replicate is the token-level average over all windows of the drawn books.

    The reference below does literally that: it draws books, collects their windows (a book
    drawn twice contributes its windows twice) and averages the NLL difference per token over
    the collected windows. The books have very different sizes, so a mean of per-book averages
    would give other percentiles.
    """
    sizes = [1, 2, 3, 5, 8, 13, 21, 34, 55, 3, 40, 7]
    books = np.repeat(np.arange(len(sizes)), sizes)
    rng = np.random.default_rng(5)
    ref = losses(len(books))
    # the change grows with the book number, so that the weighting matters
    model = ref + (0.02 * books + rng.normal(0.0, 0.05, size=len(books))) * TOKENS
    n_boot, seed = 500, 7

    draw = np.random.default_rng(seed).integers(0, len(sizes), size=(n_boot, len(sizes)))
    replicates = []
    for drawn_books in draw:
        windows = np.concatenate([np.flatnonzero(books == b) for b in drawn_books])
        replicates.append(np.exp((model[windows] - ref[windows]).sum() / (len(windows) * TOKENS)) - 1)
    expected = np.percentile(replicates, [2.5, 97.5])

    got = relative_ppl_book_interval(model, ref, TOKENS, books, n_boot=n_boot, seed=seed)
    assert np.allclose(got, expected, rtol=1e-9)

    # the unweighted alternative is clearly different here, so the check above can tell them apart
    per_book_mean = np.array([(model - ref)[books == b].mean() / TOKENS for b in range(len(sizes))])
    unweighted = np.percentile(np.expm1(per_book_mean[draw].mean(axis=1)), [2.5, 97.5])
    assert not np.allclose(unweighted, expected, rtol=1e-2)


def test_one_book_per_window_reproduces_the_window_interval():
    """When every window is its own book, the two functions resample the same units.

    With the same seed and the same number of resamples they then draw the same indices, so
    the intervals agree to rounding.
    """
    ref = losses(64)
    model = ref + np.random.default_rng(2).normal(0.5, 1.0, size=64)
    _, low, high = relative_ppl_interval(model, ref, TOKENS, n_boot=2000)
    book_low, book_high = relative_ppl_book_interval(model, ref, TOKENS, np.arange(64), n_boot=2000)
    assert np.isclose(low, book_low, rtol=1e-9) and np.isclose(high, book_high, rtol=1e-9)


def test_book_interval_is_wider_when_the_change_differs_between_books():
    """Book-to-book variation widens the book-level interval far more than the window-level one.

    Eight books of 50 windows. The change is the same inside a book (plus a little noise) and
    different between books, the situation in which windows of one book are not independent.
    """
    books = np.repeat(np.arange(8), 50)
    rng = np.random.default_rng(3)
    book_effect = rng.uniform(0.02, 0.20, size=8)[books]      # nats per token, per book
    ref = losses(400)
    model = ref + (book_effect + rng.normal(0.0, 0.005, size=400)) * TOKENS
    _, low, high = relative_ppl_interval(model, ref, TOKENS)
    book_low, book_high = relative_ppl_book_interval(model, ref, TOKENS, books)
    assert book_high - book_low > 3 * (high - low)
    assert book_low < low and high < book_high


def test_book_labels_can_be_any_values_and_the_seed_fixes_the_result():
    """Books are grouped by label value, wherever their windows sit, and a rerun returns the
    same interval.

    For a fixed seed the books are numbered in the sorted order of the labels, so a relabelling
    that keeps this order returns the identical interval.
    """
    sizes = [4, 9, 2, 7, 5, 6, 3, 8, 4, 6]
    numbered = np.repeat(np.arange(len(sizes)), sizes)
    ref = losses(len(numbered))
    model = ref + np.random.default_rng(4).normal(0.3, 0.5, size=len(numbered)) * (1 + numbered)
    first = relative_ppl_book_interval(model, ref, TOKENS, numbered)
    assert first[0] < first[1]
    assert first == relative_ppl_book_interval(model, ref, TOKENS, numbered)
    # the same grouping under other labels (the order of the labels is kept)
    assert first == relative_ppl_book_interval(model, ref, TOKENS, numbered * 10 + 100)
    assert first == relative_ppl_book_interval(model, ref, TOKENS, np.array([f"book {b:02d}" for b in numbered]))
    # the windows of a book need not be adjacent: shuffling the windows together with their
    # labels keeps the books (the sums are added in another order, hence allclose and not ==)
    order = np.random.default_rng(9).permutation(len(numbered))
    shuffled = relative_ppl_book_interval(model[order], ref[order], TOKENS, numbered[order])
    assert np.allclose(shuffled, first, rtol=1e-12)
    # another seed draws other books
    assert first != relative_ppl_book_interval(model, ref, TOKENS, numbered, seed=1)
