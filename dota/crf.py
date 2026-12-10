"""Linear-chain Conditional Random Field over the output positions.

The Transformer gives an emission score for every (position, label). The CRF
adds a learned score for every pair of neighbouring labels, so the prediction
is the best label *sequence*, not the best label at each position on its own:

    score(y) = start[y_1] + sum_t emit[t, y_t] + sum_t trans[y_{t-1}, y_t] + end[y_T]
    p(y | x) = exp(score(y)) / Z(x)

Training minimizes -log p(y | x) (forward algorithm). Prediction uses Viterbi.
Every sequence has the same length (characters, [EOS], then [PAD]), so no mask
is needed.
"""

import torch
from torch import nn


class CRF(nn.Module):
    def __init__(self, num_tags):
        super().__init__()
        self.num_tags = num_tags
        self.start = nn.Parameter(torch.zeros(num_tags))
        self.end = nn.Parameter(torch.zeros(num_tags))
        # transitions[i, j] = score of label j right after label i
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def score(self, emissions, tags):
        """Unnormalized score of the given label sequences. emissions (B, T, C), tags (B, T)."""
        emit = emissions.gather(2, tags.unsqueeze(-1)).squeeze(-1).sum(1)
        trans = self.transitions[tags[:, :-1], tags[:, 1:]].sum(1)
        return self.start[tags[:, 0]] + emit + trans + self.end[tags[:, -1]]

    def log_partition(self, emissions):
        """log Z(x) for each sequence, shape (B,)."""
        alpha = self.start + emissions[:, 0]  # (B, C)
        for t in range(1, emissions.size(1)):
            alpha = (
                torch.logsumexp(alpha.unsqueeze(2) + self.transitions.unsqueeze(0), dim=1)
                + emissions[:, t]
            )
        return torch.logsumexp(alpha + self.end, dim=1)

    def log_likelihood(self, emissions, tags):
        """log p(tags | x), shape (B,)."""
        return self.score(emissions, tags) - self.log_partition(emissions)

    def forward(self, emissions, tags):
        """Mean negative log-likelihood (the training loss)."""
        return -self.log_likelihood(emissions, tags).mean()

    @torch.no_grad()
    def decode(self, emissions):
        """Most likely label sequence (Viterbi), shape (B, T)."""
        t_len = emissions.size(1)
        score = self.start + emissions[:, 0]
        history = []
        for t in range(1, t_len):
            total = score.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, from, to)
            score, best_prev = total.max(dim=1)
            score = score + emissions[:, t]
            history.append(best_prev)
        score = score + self.end
        best = score.argmax(dim=1)
        path = [best]
        for best_prev in reversed(history):
            best = best_prev.gather(1, best.unsqueeze(1)).squeeze(1)
            path.append(best)
        path.reverse()
        return torch.stack(path, dim=1)
