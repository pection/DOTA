"""Adaptive dropout.

The paper uses adaptive dropout that "dynamically adjusts dropout rates during
training to prevent overfitting". It does not give the rule, so this repo uses
a simple one, applied after each validation:

    gap = (val_loss - train_loss) / train_loss
    gap >  tolerance  -> the model is overfitting   -> rate += step
    gap <= 0          -> no sign of overfitting      -> rate -= step
    otherwise         -> keep the rate

The rate is clipped to [p_min, p_max] and shared by every AdaptiveDropout
layer of the model. It is a buffer, so it is saved in checkpoints.
"""

import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveDropout(nn.Module):
    def __init__(self, p=0.1):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("dropout rate must be in [0, 1)")
        self.register_buffer("p", torch.tensor(float(p)))

    def forward(self, x):
        return F.dropout(x, float(self.p), self.training)

    def extra_repr(self):
        return "p=%.3f (adaptive)" % float(self.p)


class AdaptiveDropoutController:
    """Changes the rate of every AdaptiveDropout layer in a model."""

    def __init__(self, model, p_min=0.0, p_max=0.3, step=0.02, tolerance=0.05):
        if not 0.0 <= p_min <= p_max < 1.0:
            raise ValueError("need 0 <= p_min <= p_max < 1")
        self.layers = [m for m in model.modules() if isinstance(m, AdaptiveDropout)]
        self.p_min, self.p_max = p_min, p_max
        self.step, self.tolerance = step, tolerance

    @property
    def rate(self):
        return float(self.layers[0].p) if self.layers else 0.0

    def set_rate(self, p):
        p = min(max(p, self.p_min), self.p_max)
        for layer in self.layers:
            layer.p.fill_(p)
        return p

    def update(self, train_loss, val_loss):
        """Update the rate from the latest train and validation loss; return it."""
        gap = (val_loss - train_loss) / max(abs(train_loss), 1e-8)
        p = self.rate
        if gap > self.tolerance:
            p += self.step
        elif gap <= 0:
            p -= self.step
        return self.set_rate(p)
