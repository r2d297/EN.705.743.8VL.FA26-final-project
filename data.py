"""Data preparation.

BookSum (Kryscinski et al., 2022), full-book version: 151 training, 19 validation and 17 test
books, already split by book. The text is cleaned exactly as in Assignment 2 (newlines become
spaces, runs of whitespace collapse), tokenized with our Assignment 2 BPE tokenizer (vocabulary
size 2,000, trained here on the training books only) and cut into rows of seq_len + 1 token
ids, so that a row holds seq_len inputs and the same sequence shifted by one as targets.

Files written to data/ (see prepare_booksum):
    train.npy   every row of every training book                      (training)
    val.npy     an evenly spaced subset of rows from every validation book (model selection)
    test.npy    an evenly spaced subset of rows from every test book   (all reported perplexities)
    calib.npy   64 random training rows                                (E4 calibration)
    meta.json   counts and bookkeeping

Run directly to (re)build everything:   python data.py
"""

import json
import os
import time

import numpy as np

from gpt.tokenizer import Tokenizer
from gpt.tokenizer_trainer import train_tokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
TOKENIZER_DIR = os.path.join(ROOT, "tokenizer")

BOOKSUM = "ubaada/booksum-complete-cleaned"

# Base vocabulary of the Assignment 2 tokenizer: every character it can represent. Characters
# outside this set (mostly typographic quotes and dashes) are dropped at encoding time; the
# fraction dropped is recorded in meta.json.
BASE_VOCAB = list(
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "!@#$%^&*()_+-=[]{}|;':,.<>/?`~ "
    "\\"
    '"'
)


def clean_text(text):
    """Assignment 2 cleaning: newlines to spaces, then collapse every run of whitespace."""
    return " ".join(text.replace("\n", " ").split())


def load_tokenizer():
    """The BPE tokenizer shipped in tokenizer/ (built by prepare_booksum)."""
    return Tokenizer(os.path.join(TOKENIZER_DIR, "vocab.txt"), os.path.join(TOKENIZER_DIR, "merges.json"))


def pack_rows(ids, row_len):
    """Cut a token stream into non-overlapping rows of row_len ids; the partial tail is dropped."""
    n_rows = len(ids) // row_len
    return np.asarray(ids[:n_rows * row_len], dtype=np.uint16).reshape(n_rows, row_len)


def spread_subset(books, target_rows):
    """Pick about `target_rows` rows spread evenly over the books and evenly inside each book.

    Every book contributes the same number of rows unless it is too short, in which case it
    contributes all of its rows and the others make up the difference. Being deterministic, the
    same subset is evaluated in every experiment.
    """
    quota = [0] * len(books)
    remaining = target_rows
    while remaining > 0:
        open_books = [i for i, rows in enumerate(books) if quota[i] < len(rows)]
        if not open_books:
            break
        share = max(1, remaining // len(open_books))
        for i in open_books:
            take = min(share, len(books[i]) - quota[i], remaining)
            quota[i] += take
            remaining -= take
    picked = []
    for rows, q in zip(books, quota):
        index = np.linspace(0, len(rows) - 1, q).round().astype(int) if q else []
        picked.append(rows[index])
    return np.concatenate(picked), quota


def prepare_booksum(vocab_size=2000, seq_len=256, test_rows=1400, val_rows=800, calib_rows=64,
                    seed=0, force=False):
    """Download BookSum, train the tokenizer if needed, tokenize and save the packed splits.

    Skipped when data/meta.json already matches the requested settings (unless force=True).
    Returns the metadata dictionary.
    """
    meta_path = os.path.join(DATA_DIR, "meta.json")
    settings = dict(vocab_size=vocab_size, seq_len=seq_len, test_rows=test_rows, val_rows=val_rows,
                    calib_rows=calib_rows, seed=seed)
    if not force and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("settings") == settings:
            return meta

    from datasets import load_dataset   # imported here so the rest of the project does not need it

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(TOKENIZER_DIR, exist_ok=True)
    print(f"[data] loading {BOOKSUM} (books)")
    dataset = load_dataset(BOOKSUM, "books")
    splits = {name: [(b["bid"], b["title"], clean_text(b["text"])) for b in dataset[name]]
              for name in ("train", "validation", "test")}

    # the splits are by book; make sure no book text is shared between them
    seen = {}
    for name, books in splits.items():
        for bid, title, text in books:
            key = hash(text)
            if key in seen and seen[key] != name:
                raise RuntimeError(f"book {title!r} appears in both {seen[key]} and {name}")
            seen[key] = name

    # ---- tokenizer: Assignment 2 BPE, trained on the training books only
    vocab_file = os.path.join(TOKENIZER_DIR, "vocab.txt")
    if force or not os.path.exists(vocab_file) or sum(1 for _ in open(vocab_file, encoding="utf-8")) != vocab_size:
        train_txt = os.path.join(DATA_DIR, "train.txt")
        with open(train_txt, "w", encoding="utf-8") as f:
            f.writelines(text + "\n" for _, _, text in splits["train"])
        print(f"[data] training the BPE tokenizer (vocab {vocab_size}) on the training books ...")
        t0 = time.time()
        train_tokenizer(train_txt, vocab_size, BASE_VOCAB, verbose=True, out_dir=TOKENIZER_DIR)
        print(f"[data] tokenizer trained in {time.time() - t0:.0f}s")
        os.remove(train_txt)
    tokenizer = load_tokenizer()
    assert len(tokenizer.vocab) == vocab_size

    # ---- tokenize every book and cut it into rows (rows never straddle two books)
    row_len = seq_len + 1
    packed, stats = {}, {}
    for name, books in splits.items():
        t0 = time.time()
        tokenizer.unknown_chars = 0
        rows = [pack_rows(tokenizer.encode(text), row_len) for _, _, text in books]
        chars = sum(len(text) for _, _, text in books)
        packed[name] = rows
        stats[name] = dict(books=len(books), chars=chars, rows=int(sum(len(r) for r in rows)),
                           tokens=int(sum(r.size for r in rows)),
                           unknown_char_fraction=tokenizer.unknown_chars / chars)
        print(f"[data] {name}: {len(books)} books, {stats[name]['tokens']:,} tokens "
              f"({time.time() - t0:.0f}s)")

    train = np.concatenate(packed["train"])
    val, val_quota = spread_subset(packed["validation"], val_rows)
    test, test_quota = spread_subset(packed["test"], test_rows)
    rng = np.random.default_rng(seed)
    calib = train[np.sort(rng.choice(len(train), size=calib_rows, replace=False))]

    np.save(os.path.join(DATA_DIR, "train.npy"), train)
    np.save(os.path.join(DATA_DIR, "val.npy"), val)
    np.save(os.path.join(DATA_DIR, "test.npy"), test)
    np.save(os.path.join(DATA_DIR, "calib.npy"), calib)

    meta = dict(
        settings=settings, dataset=BOOKSUM, config="books", splits=stats,
        train_rows=int(len(train)), train_tokens=int(train.size),
        val_rows=int(len(val)), val_predicted_tokens=int(len(val) * seq_len), val_rows_per_book=val_quota,
        test_rows=int(len(test)), test_predicted_tokens=int(len(test) * seq_len), test_rows_per_book=test_quota,
        test_titles=[title for _, title, _ in splits["test"]],
        calib_rows=int(len(calib)),
    )
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[data] train {train.shape}, val {val.shape}, test {test.shape}, calib {calib.shape}")
    return meta


def prepare_wikitext2(split="test", seq_len=1024, max_rows=None):
    """WikiText-2 (Merity et al., 2017) tokenized with GPT-2's own tokenizer, for E6.

    Follows the usual recipe: the raw lines of the split are joined with blank lines, tokenized
    as one stream and cut into non-overlapping windows of the model's context length (1024
    inputs plus one extra token so that every input has a target). The test split is the
    held-out set; the first `max_rows` windows of the train split serve as calibration data.
    Cached in data/wikitext2_<split>.npy.
    """
    path = os.path.join(DATA_DIR, f"wikitext2_{split}.npy")
    if os.path.exists(path):
        return np.load(path)[:max_rows]
    from datasets import load_dataset
    from transformers import GPT2TokenizerFast

    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"[data] preparing the WikiText-2 {split} split with the GPT-2 tokenizer")
    lines = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
    if split != "test":
        lines = lines[:4000]                       # far more than calibration needs
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = tokenizer("\n\n".join(lines), verbose=False)["input_ids"]
    row_len = seq_len + 1
    n_rows = len(ids) // row_len
    rows = np.asarray(ids[:n_rows * row_len], dtype=np.int32).reshape(n_rows, row_len)
    np.save(path, rows)
    return rows[:max_rows]


def load_split(name):
    """Load one of the packed splits ("train", "val", "test", "calib") as a uint16 array."""
    return np.load(os.path.join(DATA_DIR, f"{name}.npy"))


if __name__ == "__main__":
    prepare_booksum(force=True)
