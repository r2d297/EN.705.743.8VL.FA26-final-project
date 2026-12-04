"""Unit tests of the data preparation helpers in data.py.

Run from the project root:   python -m pytest tests -q

These tests need no download: they exercise the pure functions that decide which text ends up
in which split and how a book is cut into rows. The experiments rely on three properties
checked here: held-out books that duplicate another split are removed, windows never overlap,
and the evaluation subset covers every book.
"""

import json
import os
import sys

import numpy as np

# make the project root importable when pytest is started from another directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data


def book(prefix, n_sentences):
    """A synthetic book: `n_sentences` distinct long sentences that all start with `prefix`."""
    return ". ".join(f"{prefix} sentence number {i} is long enough to count as a fingerprint of this book"
                     for i in range(n_sentences))


def test_clean_text_collapses_all_whitespace():
    """Newlines, tabs and runs of spaces all become single spaces (the Assignment 2 cleaning).

    The tokenizer treats the space as the only whitespace character, so any other kind has to
    be normalized before encoding.
    """
    assert data.clean_text("one\ntwo\t three   four\r\nfive") == "one two three four five"


def test_long_sentences_ignores_short_pieces():
    """Only pieces of at least min_chars characters are used as fingerprints.

    Short pieces such as "Yes" occur in unrelated books and would create false matches.
    """
    text = "Yes. " + "x" * 80 + ". No. " + "y" * 59 + ". " + "z" * 60
    assert data.long_sentences(text) == {"x" * 80, "z" * 60}


def test_duplicate_held_out_books_are_dropped():
    """A held-out book that repeats text of a split it must be independent of is removed.

    The synthetic corpus has one training book, a test book of its own, and three validation
    books: a near copy of the training book, a book that shares 30% of its sentences with the
    test book, and an independent one. Only the independent validation book may remain;
    training and test books are untouched.
    """
    train_text = book("alpha", 40)
    test_text = book("beta", 40)
    # a second edition of the training book: the same sentences plus a few of its own
    copy_of_train = train_text + ". " + book("gamma", 2)
    # 12 of 40 sentences (30%) come from the test book
    part_of_test = ". ".join(test_text.split(". ")[:12]) + ". " + book("delta", 28)
    splits = {
        "train": [(1, "Alpha", train_text)],
        "test": [(2, "Beta", test_text)],
        "validation": [(3, "Alpha, another edition", copy_of_train),
                       (4, "Delta", part_of_test),
                       (5, "Epsilon", book("epsilon", 40))],
    }
    dropped = data.drop_duplicate_books(splits, threshold=0.10)
    assert [b["title"] for b in dropped] == ["Alpha, another edition", "Delta"]
    assert [b["shares_text_with"] for b in dropped] == ["train", "test"]
    assert dropped[1]["share"] == 0.3
    assert [title for _, title, _ in splits["validation"]] == ["Epsilon"]
    assert len(splits["train"]) == 1 and len(splits["test"]) == 1


def test_a_test_book_that_is_also_a_training_book_is_dropped():
    """The test split is checked against the training split, and independent books are kept."""
    train_text = book("alpha", 30)
    splits = {
        "train": [(1, "Alpha", train_text)],
        "test": [(2, "Alpha again", train_text), (3, "Beta", book("beta", 30))],
        "validation": [(4, "Gamma", book("gamma", 30))],
    }
    dropped = data.drop_duplicate_books(splits)
    assert [(b["split"], b["title"]) for b in dropped] == [("test", "Alpha again")]
    assert [title for _, title, _ in splits["test"]] == ["Beta"]
    assert len(splits["validation"]) == 1


def test_pack_rows_makes_non_overlapping_windows():
    """A token stream is cut into consecutive rows that share no token; the remainder is dropped.

    Non-overlapping windows mean that every token is a prediction target at most once, so the
    mean loss is an average over distinct tokens.
    """
    rows = data.pack_rows(list(range(10)), row_len=4)
    assert rows.dtype == np.uint16 and rows.shape == (2, 4)
    assert rows.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]       # ids 8 and 9 do not fill a row


def test_spread_subset_covers_every_book():
    """The evaluation subset takes rows from every book, evenly, and is deterministic.

    The three books hold 10, 3 and 50 rows. Asked for 12 rows, the short book gives all 3 of
    its rows and the other two make up the difference; inside a book the rows are spread from
    its first to its last row.
    """
    books = [np.full((n, 5), i, dtype=np.uint16) + np.arange(n, dtype=np.uint16)[:, None] * 10
             for i, n in enumerate((10, 3, 50))]
    rows, quota = data.spread_subset(books, 12)
    assert sum(quota) == 12 == len(rows) and quota[1] == 3
    assert abs(quota[0] - quota[2]) <= 1                       # the two long books share the rest
    # the first and the last row of the long book are both part of its share
    from_last_book = rows[-quota[2]:]
    assert from_last_book[0].tolist() == books[2][0].tolist()
    assert from_last_book[-1].tolist() == books[2][-1].tolist()
    # same input, same subset
    again, quota_again = data.spread_subset(books, 12)
    assert np.array_equal(rows, again) and quota == quota_again


def test_book_index_follows_the_quotas_of_the_subset():
    """Every row of an evaluation subset is labelled with the book it was cut from.

    spread_subset() stores the rows book after book and returns how many each book gave. The
    book-level bootstrap interval resamples whole books, so a wrong label would move windows
    between books without any error.
    """
    books = [np.full((n, 5), i, dtype=np.uint16) for i, n in enumerate((10, 3, 50))]
    rows, quota = data.spread_subset(books, 12)
    labels = data.book_index(quota)
    assert labels.shape == (12,)
    # in this synthetic corpus every token of book i is the number i
    assert labels.tolist() == rows[:, 0].tolist()
    assert data.book_index([2, 1]).tolist() == [0, 0, 1]


def test_book_of_row_reads_the_quotas_of_the_named_split(tmp_path, monkeypatch):
    """book_of_row() labels the rows of a split from that split's own quotas in meta.json.

    This is the function experiments.Context calls. The quotas are used in the stored order:
    sorting them, or reading those of the other split, would still label the right number of
    rows and so go unnoticed in a run.
    """
    monkeypatch.setattr(data, "DATA_DIR", str(tmp_path))
    with open(tmp_path / "meta.json", "w") as f:
        json.dump(dict(val_rows_per_book=[1, 2], test_rows_per_book=[2, 1]), f)
    assert data.book_of_row("test").tolist() == [0, 0, 1]
    assert data.book_of_row("val").tolist() == [0, 1, 1]
