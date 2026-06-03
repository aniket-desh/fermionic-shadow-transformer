"""Losses for the graph-conditioned transformer.

``KLDivLoss`` is the ACTIVE training loss for this model and is model-specific
(one-hot KL against the next-token target, with padding masked). ``LabelSmoothing``
is deprecated here; it is re-exported from the shared
``src.models.transformer_core.loss`` for backward compatibility.
"""

import torch
import torch.nn as nn

from src.models.transformer_core.loss import LabelSmoothing  # noqa: F401


class KLDivLoss(nn.Module):
    def __init__(self, padding_idx):
        super(KLDivLoss, self).__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor, target: torch.Tensor):
        target_onehot = torch.zeros_like(x)
        target_onehot.scatter_(1, target.unsqueeze(1), 1.0)

        if self.padding_idx >= 0:
            target_onehot[:, self.padding_idx] = 0

        mask = torch.nonzero(target.data == self.padding_idx)  # noqa

        if mask.dim() > 0:
            target_onehot.index_fill_(0, mask.squeeze(), 0.0)

        loss = self.criterion(x, target_onehot)
        return loss
