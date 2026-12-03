
import torch
import numpy as np

'''
Class implementing a sampler for inference on a model. Given the raw logits from
an LLM model, this will sample the next token id.
'''
class Sampler:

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
			If specified, sample only from the smallest set of tokens whose cumulative probability is at least p.
			Or, if the top token has mass greater than p, the top token is returned.
			If this is specified, top_k should be None

		If top_k and top_p are both None, sample from the whole distribution (same as top_p=1.0)

		param frequency_penalty : (float)
			A penalty applied to tokens that have previously occured in the sequence. Along with
			presence_penalty, this adjusts the per-token softmax temperature.
			A penalty of 1.0 indicates no change from normal softmax.

		param presence_penalty : (float)
			A penalty applied to tokens IF they have previously occured in the sequence. Along with
			frequency_penalty, this adjusts the per-token softmax temperature.
			A penalty of 1.0 indicates no change from normal softmax.

		param temperature : (float)
			Temperature used to scale the logits before sampling.
			temperature < 1.0 produces a sharper distribution.
			temperature = 1.0 leaves the logits unchanged.
			temperature > 1.0 produces a flatter distribution.
		'''
		if top_k is not None and top_p is not None:
			raise ValueError("top_k and top_p are mutually exclusive; set only one of them")
		if top_k is not None and (not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool) or top_k < 1):
			raise ValueError("top_k must be a positive integer")
		if top_p is not None and not (0.0 < top_p <= 1.0):
			raise ValueError("top_p must be in (0, 1]")
		if temperature < 0.0:
			raise ValueError("temperature must be non-negative")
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
			A one dimensional list of logits representing an unnormalized distribution over next tokens
			These are "unsorted" in the sense that their order aligns with vocabulary order, not with probability.

		param: previous_token_ids (int numpy array)
			A one dimensional list of ids representing the previous tokens, for calculating repetition penalties.

		returns:
			- the final probability distribution that this token is sampled from
			It should be returned back to token-id order (unsorted order) before returning.
		'''
		logits = np.asarray(raw_unsorted_logits, dtype=np.float64).reshape(-1)
		vocab_size = logits.shape[0]
		previous_token_ids = np.asarray(previous_token_ids, dtype=np.int64).reshape(-1)

		# per-token temperature, 1.0 everywhere to start
		temps = np.ones(vocab_size)

		# repetition penalties, defined as in the lecture:
		#   frequency: k += (frequency_penalty - 1) * (number of past occurrences)
		#   presence:  k += (presence_penalty - 1)  if the token occurred at all
		if previous_token_ids.size > 0 and (self.frequency_penalty != 1.0 or self.presence_penalty != 1.0):
			counts = np.bincount(previous_token_ids, minlength=vocab_size)[:vocab_size].astype(np.float64)
			temps += (self.frequency_penalty - 1.0) * counts
			temps += (self.presence_penalty - 1.0) * (counts > 0)

		# dividing by a penalty only lowers a logit if the logit is positive, so shift
		# the logits into the non-negative range before applying the penalties
		if logits.min() < 0.0:
			logits = logits - logits.min()

		# apply the per-token penalty temperatures
		logits = logits / temps

		# temperature = 0 is treated as greedy decoding: all mass on the argmax of the penalized logits
		if self.temperature == 0.0:
			probs = np.zeros(vocab_size)
			probs[np.argmax(logits)] = 1.0
			return probs

		# apply the global temperature
		logits = logits / self.temperature

		# softmax (shift by max for numerical stability)
		logits = logits - logits.max()
		probs = np.exp(logits)
		probs = probs / probs.sum()

		# sort by descending probability, remembering how to undo the sort
		indices = np.argsort(-probs, kind="stable")
		undo_indices = np.argsort(indices)
		sorted_probs = probs[indices]

		# find the cutoff: how many of the top tokens to keep
		if self.top_k is not None:
			cutoff = min(self.top_k, vocab_size)
		elif self.top_p is None or self.top_p >= 1.0:
			# no truncation: keep the whole vocabulary (the float cumulative sum can reach 1.0
			# before the last token, which would otherwise drop the tail)
			cutoff = vocab_size
		else:
			cumulative = np.cumsum(sorted_probs)
			# smallest index whose cumulative mass reaches top_p; keep tokens 0..idx
			# (small tolerance so that e.g. 0.5 + 0.3 = 0.7999999... still counts as reaching 0.8)
			cutoff = int(np.searchsorted(cumulative, self.top_p - 1e-12, side="left")) + 1
			cutoff = min(cutoff, vocab_size)

		# zero out everything past the cutoff and renormalize
		sorted_probs[cutoff:] = 0.0
		sorted_probs = sorted_probs / sorted_probs.sum()

		# back to vocabulary order
		return sorted_probs[undo_indices]



	#==========================
	# for actually sampling the distribution
	def sample_one_token(self, raw_unsorted_logits, previous_token_ids):
		probs = self.make_token_distribution(raw_unsorted_logits, previous_token_ids)
		return np.random.choice(len(probs), p=probs)

	# for convenience, this is also callable
	def __call__(self, raw_unsorted_logits, previous_token_ids):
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
