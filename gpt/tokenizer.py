"""BPE (byte-pair encoding) tokenizer from Assignment 2: text -> token ids and back.

This file applies a trained tokenizer; gpt/tokenizer_trainer.py is the code that learns it. To
encode, the text is cut into words (a word carries its leading space, GPT-style), every word
is split into single characters, and adjacent symbols are merged by replaying the learned
merges in the order they were learned. The resulting subwords are looked up in the vocabulary;
the position of a subword in the vocabulary file is its token id.

In this project data.load_tokenizer() builds the tokenizer from tokenizer/vocab.txt and
tokenizer/merges.json. data.prepare_booksum() uses encode() to turn every book into the rows
of token ids that the GPT is trained and evaluated on, so the number of vocabulary entries is
the vocab_size of GPTModel (its token embedding has one row per id). evaluate.sample_text()
uses encode() and decode() for the qualitative text samples.

The assignment statement is kept below as it was handed out.
"""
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
    '''
    BPE encoder / decoder built from the two files written by train_tokenizer().

    Attributes:
    vocab, id_to_token : the list of token strings; the list index is the token id
    token_to_id : the inverse mapping, token string -> id
    merges : the learned merges as (left, right) tuples, in the order they were learned
    merge_rank : (left, right) -> index in merges; a lower rank is applied first
    unknown_chars : running count of characters that tokenize() / encode() dropped because
        they have no token. It is never reset here; a caller that wants a count per text sets
        it to 0 first (data.py does this for each split).
    '''

    # A word is an optional leading space plus a run of non-space characters
    # (GPT-style prefix). Any other space is its own chunk, so decode(encode(x)) == x
    # for text whose characters are all in the vocabulary.
    # "Non-space" is anything except " ": a newline or a tab is matched as part of a word
    # and then dropped as an unknown character. data.clean_text() turns all whitespace into
    # single spaces before the books are encoded, so this does not happen there.
    _WORD_RE = re.compile(r" ?[^ ]+| ")

    def __init__(self, vocab_file, merges_file):
        '''
        param vocab_file : a string path to vocab.txt, one token per line
        param merges_file : a string path to merges.json, a list of [left, right] pairs
        '''
        # vocab.txt: one token per line, line number (from 0) == token id.
        # rstrip("\n"), not strip(): many tokens start with a space, one is a space.
        with open(vocab_file, encoding="utf-8") as f:
            self.vocab = [line.rstrip("\n") for line in f]
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        # a list indexed by id already is the id -> token map, so this is the same object
        self.id_to_token = self.vocab

        # merges.json: [left, right] pairs in training order; index == priority.
        # JSON has no tuples, so the pairs come back as lists; they are converted to tuples
        # to be usable as dictionary keys.
        with open(merges_file, encoding="utf-8") as f:
            merges = json.load(f)
        self.merges = [tuple(m) for m in merges]
        self.merge_rank = {pair: i for i, pair in enumerate(self.merges)}

        # Characters not in the vocabulary are dropped during encode(); counted here.
        self.unknown_chars = 0
        # word -> (subwords, number of dropped characters). Text repeats the same words over
        # and over, so each distinct word runs the merge loop of _bpe() only once. The dropped
        # count is cached too, so that unknown_chars stays exact on cache hits. The cache is
        # never emptied: it holds one entry per distinct word seen.
        self._cache = {}

    # ------------------------------------------------------------------ #

    def _bpe(self, word):
        '''
        Split a word into characters, then repeatedly merge the adjacent pair
        with the lowest merge rank until none is left. Returns the subwords.

        param word : one chunk produced by _WORD_RE (a word with its optional leading
            space, or a single space)
        returns the list of subword strings. Joined together they give back the word
            without its dropped characters. The list is the cached object itself, so the
            caller must not modify it.

        Merging by lowest rank replays the training: the trainer learned the merges one at
        a time, each on text in which all earlier merges had already been applied, so a later
        merge may need a symbol that an earlier one creates (("us", "e") needs ("u", "s")
        first). This is how "mouse" becomes mo|use in the example of the assignment text.
        '''
        if word in self._cache:
            symbols, n_unknown = self._cache[word]
            self.unknown_chars += n_unknown
            return symbols

        # Start from single characters. There is no "unknown" token, so a character that is
        # not in the vocabulary cannot be represented and is left out; its two neighbours
        # become adjacent and can be merged like any other pair.
        symbols = [c for c in word if c in self.token_to_id]
        n_unknown = len(word) - len(symbols)
        self.unknown_chars += n_unknown

        # Each pass applies one merge rule everywhere it occurs in the word.
        while len(symbols) > 1:
            # Among the adjacent pairs present, take the one learned earliest. A pair that
            # was never learned ranks as infinity; if even the best pair is unlearned, no
            # merge applies any more and the word is done.
            pairs = set(zip(symbols, symbols[1:]))
            best = min(pairs, key=lambda p: self.merge_rank.get(p, float("inf")))
            if best not in self.merge_rank:
                break
            a, b = best
            merged = a + b
            # Left-to-right scan that replaces each (a, b) by the merged symbol. A match
            # consumes both symbols, so occurrences cannot overlap (the same rule as
            # merge_word() in the trainer).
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
        '''Returns the list of subword strings (useful for inspection).

        param string : the text to split
        Merges are applied inside one word at a time, never across a word boundary, so a
        space can only be the first character of a token.
        '''
        tokens = []
        for word in self._WORD_RE.findall(string):
            tokens.extend(self._bpe(word))
        return tokens

    # ------------------------------------------------------------------ #

    def encode(self, string):
        '''
        param string : a string to be encoded
        returns a list of integers (token ids)

        Characters that are not in the vocabulary are dropped without an error and added
        to self.unknown_chars. Every subword that _bpe() returns is a base character or the
        result of a learned merge, and the trainer puts both in the vocabulary, so the
        lookup below finds every subword when vocab.txt and merges.json come from the same
        training run.
        '''
        return [self.token_to_id[tok] for tok in self.tokenize(string)]

    def decode(self, list_of_integers):
        '''
        param list_of_integers : a list of token ids
        returns a string formed by decoding these ids.

        Tokens carry their own leading space, so plain concatenation restores the spacing.
        '''
        return "".join(self.id_to_token[i] for i in list_of_integers)



if __name__ == "__main__":

    # example of using this class
    # (assignment example: it expects vocab.txt and merges.json in the working directory.
    # In this project the two files are in tokenizer/, see data.load_tokenizer.)

    tok = Tokenizer("./vocab.txt", "./merges.json")
    x = tok.encode("Peter piper picked a peck of pickled peppers.")
    print(x)
    x = tok.decode(x)
    print(x) # should be our original text.
