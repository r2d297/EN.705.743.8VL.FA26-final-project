"""Unit tests of the two bootstrap intervals in evaluate.py.

Run from the project root:   python -m pytest tests -q

Every result row of E1-E5 carries a relative perplexity change with two 95% intervals: one
that resamples test windows and one that resamples whole test books. The tests use made-up
per-window losses, so they need neither the dataset nor a model, and check the properties
the tables rely on:

    the point estimate is PPL_model / PPL_reference - 1 on the original windows
    both intervals are paired: a difficulty shared by both models cancels
    the book-level interval weights a book by its number of windows
    it is much wider than the window-level one when the change differs strongly between
    books, and equal to it when every window is its own book
"""

import os
import sys

import numpy as np

# make the project root importable when pytest is started from another directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate import relative_ppl_book_interval, relative_ppl_interval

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
