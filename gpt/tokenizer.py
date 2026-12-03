import json
import re

'''
This class should be constructed with trained tokenizer data:
vocab_file : a string path to a vocab.txt file
merges_file : a string path to a merges.json file

The class should implement two methods:
encode(string): returns a list of integer ids (tokenized text)
decode(list_of_ids): returns a string re-assembled from token ids

You may assume that only a single sample is passed in at a time (no batching).
You can add additional methods, classes, etc as you find helpful.

Important: Unlike Assignment 2, our vocabulary and merges may include
punctuation. Just treat all non-space characters equally.

---

Notes on validating your solution:

A good sanity check is that decode(encode(x)) should return x.

Additionally, make sure that the tokenizer is using the largest pairs available.
For example, if your merges contain: ("m","o"), ("u","s"), ("us","e"), then
"mouse" should be represented as mo|use, and not something like m|o|u|s|e. While both
of these pass the initial sanity check above, the latter solution is less correct.

'''

class Tokenizer:

    # A word is an optional leading space plus a run of non-space characters
    # (GPT-style prefix). Any other space is its own chunk, so decode(encode(x)) == x.
    _WORD_RE = re.compile(r" ?[^ ]+| ")

    def __init__(self, vocab_file, merges_file):
        # vocab.txt: one token per line, line number == token id.
        # rstrip("\n"), not strip(): many tokens start with a space, one is a space.
        with open(vocab_file, encoding="utf-8") as f:
            self.vocab = [line.rstrip("\n") for line in f]
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        self.id_to_token = self.vocab

        # merges.json: [left, right] pairs in training order; index == priority.
        with open(merges_file, encoding="utf-8") as f:
            merges = json.load(f)
        self.merges = [tuple(m) for m in merges]
        self.merge_rank = {pair: i for i, pair in enumerate(self.merges)}

        # Characters not in the vocabulary are dropped during encode(); counted here.
        self.unknown_chars = 0
        self._cache = {}

    # ------------------------------------------------------------------ #

    def _bpe(self, word):
        '''
        Split a word into characters, then repeatedly merge the adjacent pair
        with the lowest merge rank until none is left. Returns the subwords.
        '''
        if word in self._cache:
            symbols, n_unknown = self._cache[word]
            self.unknown_chars += n_unknown
            return symbols

        symbols = [c for c in word if c in self.token_to_id]
        n_unknown = len(word) - len(symbols)
        self.unknown_chars += n_unknown

        while len(symbols) > 1:
            pairs = set(zip(symbols, symbols[1:]))
            best = min(pairs, key=lambda p: self.merge_rank.get(p, float("inf")))
            if best not in self.merge_rank:
                break
            a, b = best
            merged = a + b
            out = []
            i = 0
            n = len(symbols)
            while i < n:
                if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                    out.append(merged)
                    i += 2
                else:
                    out.append(symbols[i])
                    i += 1
            symbols = out

        self._cache[word] = (symbols, n_unknown)
        return symbols

    def tokenize(self, string):
        '''Returns the list of subword strings (useful for inspection).'''
        tokens = []
        for word in self._WORD_RE.findall(string):
            tokens.extend(self._bpe(word))
        return tokens

    # ------------------------------------------------------------------ #

    def encode(self, string):
        '''
        param string : a string to be encoded
        returns a list of integers (token ids)
        '''
        return [self.token_to_id[tok] for tok in self.tokenize(string)]

    def decode(self, list_of_integers):
        '''
        param list_of_integers : a list of token ids
        returns a string formed by decoding these ids.
        '''
        return "".join(self.id_to_token[i] for i in list_of_integers)



if __name__ == "__main__":

    # example of using this class

    tok = Tokenizer("./vocab.txt", "./merges.json")
    x = tok.encode("Peter piper picked a peck of pickled peppers.")
    print(x)
    x = tok.decode(x)
    print(x) # should be our original text.
