"""Trainer for the BPE tokenizer (Assignment 2): learns which character sequences become tokens.

Byte-pair encoding starts from a vocabulary of single characters and repeatedly replaces the
most frequent adjacent pair of symbols in the training text by one new symbol, until the
vocabulary has the requested size. Character sequences that occur often are merged early, so
common words tend to become a single token while rare words stay split into several pieces.
The ordered list of merges is what gpt/tokenizer.py replays to encode new text.

In this project data.prepare_booksum() calls train_tokenizer() on the text of the training
books only, so the validation and test books have no influence on the vocabulary. The two
output files go to tokenizer/; training is skipped when that directory already holds a
vocabulary of the requested size.

The assignment statement is kept below as it was handed out.
"""
import json
import os
from collections import Counter, defaultdict

'''
Your assignment is to implement BPE in the following method. You can add
classes or other routines if you find them helpful.

This method should save two output files:
./vocab.txt : a list of the final vocabulary in order, one entry per line
./merges.json : a list of tuples of merges, in order

NOTE: Typically these file extensions are reversed (the vocabulary is a
json file and the merge list is a txt file), but for our purposes this way seems
simplier.

Does not need to return anything.

-------

This should implement a GPT-style tokenizer which prefixes words with a space.
You can assume that the base vocabulary contains all single characters that will occur.
Treat punctuation (besides spaces) just like the other characters.

You do NOT need to worry about using a placeholder token in place of a space.
You do NOT need to worry about special tokens (pad, bos, eos, unk, etc.). We have not covered these yet.

IMPORTANT: If there are ties while computing the merges, you should use lexigraphic order to resolve.
Points will be taken off if a different tie-break is used as it will not match the homework solution.

For example, if the pairs ('ab','out') and ('sp','ite') are tied for most occuring,
then "about" should be recorded before "spite".

'''


def count_words(txt_file, base_set):
    '''
    Read the text file and count word occurrences, GPT-style: every word
    except the first on a line is prefixed with a space.

    Words containing characters outside the base vocabulary are skipped.
    Returns (word_counts, num_skipped).

    param txt_file : a string path to a UTF-8 text file
    param base_set : the set of single characters that may appear in a word
    returns word_counts : a Counter {word string: number of occurrences}
            num_skipped : the number of word occurrences that were left out

    The pair statistics of BPE depend only on how often each distinct word occurs, so the
    trainer works on this table and never looks at the full text again. Since pairs are
    counted inside words only, no learned token can span two words.

    A skipped word is left out as a whole. The tokenizer behaves differently at encoding
    time: it drops only the unknown characters and keeps the rest of the word.
    '''
    word_counts = Counter()
    skipped = 0
    with open(txt_file, encoding="utf-8") as f:
        for line in f:
            # split() cuts at every run of whitespace, so repeated spaces and the line break
            # leave no trace
            words = line.split()
            for i, w in enumerate(words):
                # the space in front of a word becomes its first character; the first word
                # of a line has no space in front of it
                if i > 0:
                    w = " " + w
                if all(c in base_set for c in w):
                    word_counts[w] += 1
                else:
                    skipped += 1
    return word_counts, skipped


def get_pairs(symbols):
    '''Adjacent-pair counts within a single word (a list of symbols).

    param symbols : a list of strings, the current pieces of one word
    returns a Counter {(left, right): number of positions where left is followed by right}.
        Overlapping positions all count: ["a", "a", "a"] gives {("a", "a"): 2}.
    '''
    pairs = Counter()
    for i in range(len(symbols) - 1):
        pairs[(symbols[i], symbols[i + 1])] += 1
    return pairs


def merge_word(symbols, a, b, new_token):
    '''Replace every adjacent (a, b) in symbols with new_token.

    param symbols : a list of strings, the current pieces of one word
    param a, b : the left and right symbol of the pair to merge
    param new_token : the symbol that replaces the pair (a + b)
    returns a new list; symbols itself is not modified, which lets train_tokenizer compare
        the pairs of the word before and after the merge.

    The scan goes left to right and a match consumes both symbols, so matches do not
    overlap: ["a", "a", "a"] with the pair ("a", "a") becomes ["aa", "a"].
    '''
    out = []
    i = 0
    n = len(symbols)
    while i < n:
        if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(new_token)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def train_tokenizer(txt_file, vocab_size, base_vocabulary, verbose=False, out_dir="."):
    '''
    param : txt_file - a string path to a text file of data, i.e. "./data.txt"
    param : vocab_size - integer specifying the final vocab size
    param : base_vocabulary - list of strings to add to the vocabulary by default

    saves (into out_dir):
    vocab.txt : the final vocabulary, one entry per line: the base vocabulary first, then the
        new tokens in the order they were learned. The line number is the token id.
    merges.json : a list of [left, right] merges, in the order they were learned

    optional:
    verbose - print progress
    out_dir - directory to write vocab.txt / merges.json into (default: current directory)

    Returns nothing. When several pairs are equally frequent, the smallest pair in
    lexicographic order is merged first (left symbols are compared first, then right
    symbols, by character code), so the merge order is fully determined by the pair counts.
    Training stops early, with fewer than vocab_size entries, if no pair is left to merge.
    '''

    vocab = list(base_vocabulary)
    vocab_set = set(vocab)
    merges = []

    # Step 1: word frequencies, so each unique word is processed once.
    word_counts, skipped = count_words(txt_file, vocab_set)
    if verbose:
        print(f"{sum(word_counts.values())} words, {len(word_counts)} unique, "
              f"{skipped} skipped (chars outside base vocab)")

    # Step 2: expand each word into a list of base characters.
    # Three parallel lists: splits[i] is the current segmentation of words[i], which occurs
    # counts[i] times in the text. Only splits changes during training.
    words = list(word_counts.keys())
    counts = [word_counts[w] for w in words]
    splits = [list(w) for w in words]

    # Pair counts weighted by word frequency, plus pair -> words containing it.
    # Both are updated incrementally, so a merge only touches affected words.
    # A pair that occurs c times inside a word occurs c * counts[idx] times in the text.
    pair_counts = Counter()
    pair_to_words = defaultdict(set)
    for idx, syms in enumerate(splits):
        for pair, c in get_pairs(syms).items():
            pair_counts[pair] += c * counts[idx]
            pair_to_words[pair].add(idx)

    # Step 3: repeat until the desired vocab size is reached.
    while len(vocab) < vocab_size:
        if not pair_counts:
            if verbose:
                print("No pairs left to merge; stopping early.")
            break

        # 3a) most frequent pair; ties resolved by lexicographic order of the pair.
        # The key (-count, pair) makes min() return the highest count and, among equal
        # counts, the smallest pair.
        best, best_count = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        # safeguard only: step 3b deletes a pair as soon as its count reaches zero, so the
        # best count is not expected to be zero or negative
        if best_count <= 0:
            break
        a, b = best
        new_token = a + b

        # 3b) merge the pair in every word that contains it, updating counts.
        # list() takes a snapshot of the set, because the loop body removes idx from it.
        for idx in list(pair_to_words[best]):
            old_syms = splits[idx]
            new_syms = merge_word(old_syms, a, b, new_token)
            splits[idx] = new_syms
            cnt = counts[idx]

            # Take this word's contribution out for all of its old pairs, then put it back
            # for all of its new pairs. Pairs that the merge did not touch are subtracted and
            # re-added with the same amount; what remains is the change caused by the merge:
            # (a, b) disappears and the pairs around it now contain new_token.
            for pair, c in get_pairs(old_syms).items():
                pair_counts[pair] -= c * cnt
                # remove exhausted pairs, so that an empty pair_counts means "nothing left
                # to merge" and min() above only scans pairs that still occur
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                pair_to_words[pair].discard(idx)
            for pair, c in get_pairs(new_syms).items():
                pair_counts[pair] += c * cnt
                pair_to_words[pair].add(idx)

        # every word that contained the pair has been merged, so no word contains it now
        pair_to_words.pop(best, None)

        # 3c) record the merge and add the new subword to the vocabulary.
        # Two different merges can spell the same string, e.g. ("a", "bc") and ("ab", "c").
        # The merge is recorded each time but the token is added only once, so there can be
        # more merges than new vocabulary entries.
        merges.append((a, b))
        if new_token not in vocab_set:
            vocab.append(new_token)
            vocab_set.add(new_token)

        if verbose and len(merges) % 500 == 0:
            print(f"  {len(merges)} merges, vocab size {len(vocab)}")

    # Save outputs.
    # One token per line: the Tokenizer reads the line number back as the token id. The
    # (left, right) tuples in merges are written as JSON arrays.
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "vocab.txt"), "w", encoding="utf-8") as f:
        for tok in vocab:
            f.write(tok + "\n")

    with open(os.path.join(out_dir, "merges.json"), "w", encoding="utf-8") as f:
        json.dump(merges, f)

    if verbose:
        print(f"Saved vocab.txt ({len(vocab)} entries) and merges.json ({len(merges)} merges)")




if __name__ == "__main__":

    # example of using this method.
    # (assignment example: it expects data.txt in the working directory. In this project
    # train_tokenizer is called by data.prepare_booksum, with the same base characters.)

    base = "abcdefghijklmnopqrstuvwxyz"
    base += "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    base += "0123456789"
    base += "!@#$%^&*()_+-=[]{}|;':,.<>/?`~ "
    base += "\\"
    base += '"'

    train_tokenizer("./data.txt", len(base)+1000, [c for c in base])
