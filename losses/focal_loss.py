import torch
import torch.nn as nn


class BCEFocalLoss(nn.Module):
    """
    Focal loss.
    """
    def __init__(self, gamma=2, alpha=0.75, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, input, target):
        alpha = self.alpha
        pt = torch.clamp(input, min=0.0001, max=0.9999)
        loss = -alpha * (1 - pt) ** self.gamma * target * torch.log(pt) - (1 - alpha) * pt ** self.gamma * (1 - target) * torch.log(1 - pt)
        if self.reduction == "none":
            return loss
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


class WBCELoss(nn.Module):
    """
    Weighted loss according to classes.
    """
    def __init__(self, alpha=3, reduction="mean"):
        super().__init__()
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, input, target):
        alpha = self.alpha
        pt = torch.clamp(input, min=0.0001, max=0.999)
        loss = -alpha * target * torch.log(pt) - (1 - target) * torch.log(1 - pt)

        if self.reduction == "none":
            return loss
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()