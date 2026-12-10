"""Retrieval-augmented decoding (the "RAG" part of DOTA).

The paper adds Retrieval-Augmented Generation to the recognizer but does not
describe the module. This repository implements it as a decoding step that
needs no extra training:

1. Retrieve: look up the words of a lexicon that are closest to the model's
   prediction (character bigram overlap, ties broken by edit distance).
2. Re-score: compute log p(word | image) for each retrieved word with the
   recognizer itself (CRF or softmax sequence probability).
3. Decide: return the best retrieved word if its log-probability is within
   ``margin`` of the model's own prediction; otherwise keep the prediction.

With ``margin = inf`` the output is always a lexicon word (the classic
lexicon-constrained setting). With a finite margin, words outside the lexicon
are still possible when the model is confident about them. A prediction that
is already in the lexicon is kept as is.
"""

import math
from collections import defaultdict

from .metrics import edit_distance


def _grams(word, n):
    padded = "^" + word + "$"
    return {padded[i : i + n] for i in range(len(padded) - n + 1)}


class LexiconRetriever:
    def __init__(self, words, tokenizer=None, n=2):
        self.n = n
        self.tokenizer = tokenizer
        seen, vocab = set(), []
        for w in words:
            w = tokenizer.filter(w) if tokenizer is not None else w.strip().lower()
            if not w or w in seen:
                continue
            if tokenizer is not None and not tokenizer.is_valid(w):
                continue
            seen.add(w)
            vocab.append(w)
        self.words = vocab
        self._set = seen
        self._grams = [_grams(w, n) for w in vocab]
        self._index = defaultdict(list)
        for i, grams in enumerate(self._grams):
            for g in grams:
                self._index[g].append(i)

    @classmethod
    def from_file(cls, path, tokenizer=None, n=2):
        with open(path, encoding="utf-8") as f:
            return cls((line.strip() for line in f), tokenizer, n)

    def __len__(self):
        return len(self.words)

    def __contains__(self, word):
        word = self.tokenizer.filter(word) if self.tokenizer is not None else word.lower()
        return word in self._set

    def retrieve(self, query, k=10):
        """Up to k (word, similarity) pairs, most similar first. k <= 0 returns all words."""
        query = self.tokenizer.filter(query) if self.tokenizer is not None else query.lower()
        q = _grams(query, self.n)
        overlap = defaultdict(int)
        for g in q:
            for i in self._index.get(g, ()):
                overlap[i] += 1
        candidates = range(len(self.words)) if k <= 0 else overlap.keys()
        ranked = sorted(
            (
                (
                    2.0 * overlap.get(i, 0) / (len(q) + len(self._grams[i])),
                    -edit_distance(query, self.words[i]),
                    self.words[i],
                )
                for i in candidates
            ),
            key=lambda x: (-x[0], -x[1], x[2]),
        )
        if k > 0:
            ranked = ranked[:k]
        return [(word, sim) for sim, _, word in ranked]


def retrieval_augmented_decode(model, emissions, predictions, retriever, k=10, margin=math.inf):
    """Apply steps 1-3 above to a batch. emissions: (B, T, C) from model(images)."""
    tok = model.tokenizer
    outputs = []
    for i, pred in enumerate(predictions):
        if pred and pred in retriever:
            outputs.append(pred)
            continue
        candidates = [w for w, _ in retriever.retrieve(pred, k)]
        if not candidates:
            outputs.append(pred)
            continue
        em = emissions[i : i + 1]
        targets = tok.encode_batch(candidates).to(em.device)
        scores = model.sequence_log_prob(em.expand(len(candidates), -1, -1), targets)
        best = int(scores.argmax())
        if tok.is_valid(pred):
            own = float(model.sequence_log_prob(em, tok.encode(pred).unsqueeze(0).to(em.device)))
        else:
            own = -math.inf
        outputs.append(candidates[best] if float(scores[best]) >= own - margin else pred)
    return outputs
