"""Next-token sampler (Assignment 7): turns the logits of one position into one token id.

The model returns one raw logit per vocabulary entry. The sampler reshapes the distribution
that these logits define, always in the same order, and then draws from it:

    1. repetition penalties   lower the logits of tokens that already occur in the sequence
    2. temperature            divide every logit by T; T < 1 sharpens the distribution,
                              T > 1 flattens it, T = 0 is greedy decoding (argmax)
    3. softmax                logits -> probabilities
    4. truncation             top-k keeps the k most probable tokens; top-p keeps the smallest
                              set of tokens whose probabilities add up to at least p
    5. renormalize the kept probabilities and draw one token

In this project evaluate.sample_text() uses the sampler for the side-by-side text samples of
experiment E1, with top-k and a temperature and without penalties. It seeds NumPy's random
generator first, so that different models are sampled with the same random numbers. The
perplexity measurements do not use the sampler: they read the full distribution.

Everything here works on NumPy arrays for a single sequence (no batching).
"""

import numpy as np

'''
Class implementing a sampler for inference on a model. Given the raw logits from
an LLM model, this will sample the next token id.
'''
class Sampler:
	'''
	Holds the sampling settings. Calling the object with (logits, previous token ids) returns
	one sampled token id. make_token_distribution() returns the distribution that the token
	is drawn from; it contains no randomness.
	'''

	def __init__(
		self,
		top_k=None,
		top_p=None,
		frequency_penalty=1.0,
		presence_penalty=1.0,
		temperature=1.0
	):
		'''
		param top_k : (None or int)
			If specified, only the top k logits should be used during sampling
			If this is specified, top_p should be None

		param top_p : (None or float)
			If specified, sample only from the smallest set of tokens whose cumulative
			probability is at least p.
			Or, if the top token has mass greater than p, the top token is returned.
			If this is specified, top_k should be None

		If top_k and top_p are both None, sample from the whole distribution (same as top_p=1.0)

		param frequency_penalty : (float)
			A penalty applied to tokens that have previously occured in the sequence. Along with
			presence_penalty, this adjusts the per-token softmax temperature.
			A penalty of 1.0 indicates no change from normal softmax.
			It grows with the number of occurrences: each one adds (frequency_penalty - 1)
			to the temperature of that token.

		param presence_penalty : (float)
			A penalty applied to tokens IF they have previously occured in the sequence. Along with
			frequency_penalty, this adjusts the per-token softmax temperature.
			A penalty of 1.0 indicates no change from normal softmax.
			It adds (presence_penalty - 1) to the temperature of that token once, however
			often the token occurred.

		param temperature : (float)
			Temperature used to scale the logits before sampling.
			temperature < 1.0 produces a sharper distribution.
			temperature = 1.0 leaves the logits unchanged.
			temperature > 1.0 produces a flatter distribution.
			temperature = 0.0 puts all probability on the most likely token (greedy decoding).

		raises ValueError if top_k and top_p are both given, if top_k is not a positive
		integer, if top_p is outside (0, 1], if temperature is negative or if a penalty is
		below 1.0.
		'''
		if top_k is not None and top_p is not None:
			raise ValueError("top_k and top_p are mutually exclusive; set only one of them")
		# bool is a subclass of int in Python, so without the explicit test True would be
		# accepted as k = 1
		if top_k is not None and (not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool) or top_k < 1):
			raise ValueError("top_k must be a positive integer")
		if top_p is not None and not (0.0 < top_p <= 1.0):
			raise ValueError("top_p must be in (0, 1]")
		if temperature < 0.0:
			raise ValueError("temperature must be non-negative")
		# a penalty below 1.0 would lower the per-token temperature and make repeated tokens
		# more likely instead of less
		if frequency_penalty < 1.0 or presence_penalty < 1.0:
			raise ValueError("penalties are multipliers >= 1.0 (1.0 means no penalty)")

		self.top_k = top_k
		self.top_p = top_p
		self.frequency_penalty = frequency_penalty
		self.presence_penalty = presence_penalty
		self.temperature = temperature


	def make_token_distribution(self, raw_unsorted_logits, previous_token_ids):
		'''
		param: raw_unsorted_logits (float numpy array)
			A one dimensional list of logits representing an unnormalized distribution over
			next tokens. These are "unsorted" in the sense that their order aligns with
			vocabulary order, not with probability.

		param: previous_token_ids (int numpy array)
			A one dimensional list of ids representing the previous tokens, for calculating
			repetition penalties. Ids at or above the vocabulary size are ignored; a
			negative id raises ValueError (np.bincount).

		returns:
			- the final probability distribution that this token is sampled from
			It should be returned back to token-id order (unsorted order) before returning.
			A float64 array with one entry per vocabulary id. The entries add up to 1;
			tokens removed by top-k or top-p have probability exactly 0.
		'''
		# float64 keeps round-off small in the exponentials and in the cumulative sum that
		# top-p compares with p
		logits = np.asarray(raw_unsorted_logits, dtype=np.float64).reshape(-1)
		vocab_size = logits.shape[0]
		previous_token_ids = np.asarray(previous_token_ids, dtype=np.int64).reshape(-1)

		# per-token temperature, 1.0 everywhere to start
		temps = np.ones(vocab_size)

		# repetition penalties, defined as in the lecture:
		#   frequency: k += (frequency_penalty - 1) * (number of past occurrences)
		#   presence:  k += (presence_penalty - 1)  if the token occurred at all
		# where k is the per-token temperature. counts[t] is the number of times token t
		# occurs in previous_token_ids: minlength pads the result to the vocabulary size and
		# the slice drops ids beyond it.
		if previous_token_ids.size > 0 and (self.frequency_penalty != 1.0 or self.presence_penalty != 1.0):
			counts = np.bincount(previous_token_ids, minlength=vocab_size)[:vocab_size].astype(np.float64)
			temps += (self.frequency_penalty - 1.0) * counts
			temps += (self.presence_penalty - 1.0) * (counts > 0)

		# dividing by a penalty only lowers a logit if the logit is positive, so shift
		# the logits into the non-negative range before applying the penalties
		# (softmax does not change when a constant is added to every logit, so the shift
		# alone leaves the distribution as it was; it is applied with or without penalties)
		if logits.min() < 0.0:
			logits = logits - logits.min()

		# apply the per-token penalty temperatures: the positive logit of a token that
		# occurred before shrinks, so the token loses probability to the others
		logits = logits / temps

		# temperature = 0 is greedy decoding: all mass on the argmax of the penalized logits
		if self.temperature == 0.0:
			probs = np.zeros(vocab_size)
			probs[np.argmax(logits)] = 1.0
			return probs

		# apply the global temperature: T < 1 widens the differences between the logits,
		# which sharpens the softmax; T > 1 narrows them, which flattens it
		logits = logits / self.temperature

		# softmax (shift by max for numerical stability)
		logits = logits - logits.max()
		probs = np.exp(logits)
		probs = probs / probs.sum()

		# sort by descending probability, remembering how to undo the sort
		# The sort is stable: tokens with equal probability stay in token-id order, so the
		# cut below does not depend on the sorting algorithm. undo_indices[t] is the rank of
		# token t in sorted order.
		indices = np.argsort(-probs, kind="stable")
		undo_indices = np.argsort(indices)
		sorted_probs = probs[indices]

		# find the cutoff: how many of the top tokens to keep
		# top-k keeps the same number of tokens whatever the distribution looks like; top-p
		# keeps few tokens when the model is confident and many when the distribution is flat
		if self.top_k is not None:
			cutoff = min(self.top_k, vocab_size)
		elif self.top_p is None or self.top_p >= 1.0:
			# no truncation: keep the whole vocabulary (the float cumulative sum can reach 1.0
			# before the last token, which would otherwise drop the tail)
			cutoff = vocab_size
		else:
			cumulative = np.cumsum(sorted_probs)
			# smallest index whose cumulative mass reaches top_p; keep tokens 0..idx
			# (small tolerance so that a rounded sum such as 0.7 + 0.1 = 0.7999999999999999
			# still counts as reaching 0.8)
			cutoff = int(np.searchsorted(cumulative, self.top_p - 1e-12, side="left")) + 1
			cutoff = min(cutoff, vocab_size)

		# zero out everything past the cutoff and renormalize: the probability of the removed
		# tail is spread over the kept tokens in proportion to their own probabilities
		sorted_probs[cutoff:] = 0.0
		sorted_probs = sorted_probs / sorted_probs.sum()

		# back to vocabulary order
		return sorted_probs[undo_indices]



	#==========================
	# for actually sampling the distribution
	def sample_one_token(self, raw_unsorted_logits, previous_token_ids):
		'''
		Draw one token id from the distribution of make_token_distribution (same parameters).

		returns the sampled token id, an integer in [0, vocabulary size)

		The draw uses NumPy's global random generator, so calling np.random.seed() beforehand
		makes it reproducible (evaluate.sample_text does this).
		'''
		probs = self.make_token_distribution(raw_unsorted_logits, previous_token_ids)
		return np.random.choice(len(probs), p=probs)

	# for convenience, this is also callable
	def __call__(self, raw_unsorted_logits, previous_token_ids):
		'''Same as sample_one_token: sampler(logits, previous_token_ids) returns a token id.'''
		return self.sample_one_token(raw_unsorted_logits, previous_token_ids)




if __name__ == "__main__":

    # example of using this with dummy data, keeping everything in token ids

    sampler = Sampler(top_p=0.8, frequency_penalty=1.1, presence_penalty=1.1)

    sequence = [1,2,3,4,5]

    for i in range(10):
    	# fake logits for a vocab of size 500
    	logits = np.random.randn(500)

    	# get next token in sequence
    	next_token = sampler(logits, sequence)
    	sequence.append(next_token)

    print(sequence)
