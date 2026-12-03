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
    '''
    word_counts = Counter()
    skipped = 0
    with open(txt_file, encoding="utf-8") as f:
        for line in f:
            words = line.split()
            for i, w in enumerate(words):
                if i > 0:
                    w = " " + w
                if all(c in base_set for c in w):
                    word_counts[w] += 1
                else:
                    skipped += 1
    return word_counts, skipped


def get_pairs(symbols):
    '''Adjacent-pair counts within a single word (a list of symbols).'''
    pairs = Counter()
    for i in range(len(symbols) - 1):
        pairs[(symbols[i], symbols[i + 1])] += 1
    return pairs


def merge_word(symbols, a, b, new_token):
    '''Replace every adjacent (a, b) in symbols with new_token.'''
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

    saves:
    ./vocab.txt : a list of the final vocabulary in order, one entry per line, ties broken alphabetically
    ./merges.json : a list of tuples of merges, in order

    optional:
    verbose - print progress
    out_dir - directory to write vocab.txt / merges.json into (default: current directory)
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
    words = list(word_counts.keys())
    counts = [word_counts[w] for w in words]
    splits = [list(w) for w in words]

    # Pair counts weighted by word frequency, plus pair -> words containing it.
    # Both are updated incrementally, so a merge only touches affected words.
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
        best, best_count = min(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if best_count <= 0:
            break
        a, b = best
        new_token = a + b

        # 3b) merge the pair in every word that contains it, updating counts.
        for idx in list(pair_to_words[best]):
            old_syms = splits[idx]
            new_syms = merge_word(old_syms, a, b, new_token)
            splits[idx] = new_syms
            cnt = counts[idx]

            for pair, c in get_pairs(old_syms).items():
                pair_counts[pair] -= c * cnt
                if pair_counts[pair] <= 0:
                    del pair_counts[pair]
                pair_to_words[pair].discard(idx)
            for pair, c in get_pairs(new_syms).items():
                pair_counts[pair] += c * cnt
                pair_to_words[pair].add(idx)

        pair_to_words.pop(best, None)

        # 3c) record the merge and add the new subword to the vocabulary.
        merges.append((a, b))
        if new_token not in vocab_set:
            vocab.append(new_token)
            vocab_set.add(new_token)

        if verbose and len(merges) % 500 == 0:
            print(f"  {len(merges)} merges, vocab size {len(vocab)}")

    # Save outputs.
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

    base = "abcdefghijklmnopqrstuvwxyz"
    base += "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    base += "0123456789"
    base += "!@#$%^&*()_+-=[]{}|;':,.<>/?`~ "
    base += "\\"
    base += '"'

    train_tokenizer("./data.txt", len(base)+1000, [c for c in base])
