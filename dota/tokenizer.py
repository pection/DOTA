"""Character tokenizer: text <-> fixed-length label sequences.

Every image gets exactly ``max_length + 1`` labels: the characters, one [EOS],
then [PAD] up to the end. "coffee" with max_length 8 becomes

    c o f f e e [EOS] [PAD] [PAD]

so each output position of the model has a label, which is what the CRF needs.
"""

import string

import torch

CHARSETS = {
    # Case-insensitive letters and digits: the standard scene-text benchmark setting.
    "36": string.digits + string.ascii_lowercase,
    # Digits, both cases and ASCII punctuation.
    "94": string.digits + string.ascii_lowercase + string.ascii_uppercase + string.punctuation,
}


class Tokenizer:
    PAD = 0
    EOS = 1
    SPECIALS = ("[PAD]", "[EOS]")

    def __init__(self, charset="36", max_length=25):
        chars = CHARSETS.get(charset, charset)
        if len(set(chars)) != len(chars):
            raise ValueError("charset has repeated characters")
        self.charset = chars
        self.max_length = max_length
        self.case_sensitive = any(c.isupper() for c in chars)
        self.itos = list(self.SPECIALS) + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @property
    def num_classes(self):
        return len(self.itos)

    @property
    def seq_len(self):
        return self.max_length + 1

    def normalize(self, text):
        """Lower-case for a case-insensitive charset."""
        return text if self.case_sensitive else text.lower()

    def filter(self, text):
        """Normalize, then drop characters outside the charset (used for scoring)."""
        return "".join(c for c in self.normalize(text) if c in self.charset)

    def is_valid(self, text):
        """True if the label can be encoded as is: not empty, in charset, short enough."""
        text = self.normalize(text)
        return 0 < len(text) <= self.max_length and all(c in self.charset for c in text)

    def encode(self, text):
        text = self.normalize(text)
        if not self.is_valid(text):
            raise ValueError("cannot encode %r with this charset/max_length" % text)
        ids = [self.stoi[c] for c in text] + [self.EOS]
        ids += [self.PAD] * (self.seq_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def encode_batch(self, texts):
        return torch.stack([self.encode(t) for t in texts])

    def decode(self, ids):
        """Characters up to the first [EOS]; [PAD] is skipped."""
        out = []
        for i in ids.tolist() if torch.is_tensor(ids) else ids:
            if i == self.EOS:
                break
            if i != self.PAD:
                out.append(self.itos[i])
        return "".join(out)

    def decode_batch(self, ids):
        return [self.decode(row) for row in ids]
