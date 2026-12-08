import torch
import torch.nn as nn
import torch.nn.functional as F


class VGAELoss(nn.Module):
    """
    Loss func for VGAE model, ie. cross_entropy + kl_divergence.
    """
    def __init__(self, norm, weight_tensor):
        super(VGAELoss, self).__init__()
        self.norm = norm
        self.weight_tensor = weight_tensor

    def forward(self, pred, label, mean, logstd):
        loss = self.norm * F.binary_cross_entropy(pred, label, weight=self.weight_tensor)
        kl_divergence = 0.5 / pred.size(0) * (1 + 2 * logstd - mean**2 - torch.exp(logstd)**2).sum(1).mean()
        loss -= kl_divergence
        return loss