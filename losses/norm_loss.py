import torch
from torch import nn
from einops import repeat

from metrics.likelyhood import flat_gmm


class GMMNormalizeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = 'GMMNormalizeLoss'
    
    def forward(self, weight, mean, var, samples, num_samples, hists):
        weight, mean, var, samples, num_samples = flat_gmm(weight, mean, var, samples, num_samples)
        loss = (-(1 + torch.log(var) - var) * weight * 0.5).sum(-1)
        loss = loss.masked_select(num_samples > 0).mean()
        return loss