import torch
from torch import nn
import numpy as np
from einops import rearrange

from models.seq_model import get_batch_mask
from metrics.likelyhood import flat_gmm


class MDNLoss(nn.Module):
    def __init__(self, select_step=None):
        super().__init__()
        self.name = 'MDNLoss'
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))

    def forward(self, weight, mean, var, samples, num_samples, hists):
        weight, mean, var, samples, num_samples = flat_gmm(weight, mean, var, samples, num_samples, self.select_step)

        dist = torch.distributions.Normal(loc=mean, scale=var)
        loss = torch.stack([torch.exp(dist.log_prob(samples[..., i:i+1]))
                            for i in range(samples.size(-1))], 1)  # (B, num_samples, num_model)
        loss = torch.sum(loss * weight.unsqueeze(1), dim=-1)  # (B, num_samples)

        mask = get_batch_mask(samples.size(0), samples.size(-1), num_samples.long())
        loss = loss.masked_select(~mask)
        loss = torch.mean(-torch.log(loss + 0.0001))
        return loss


class SampledMDNLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = 'SampledMDNLoss'

    def forward(self, weight, mean, var, samples, num_samples, hists):
        dist = torch.distributions.Normal(loc=mean, scale=var)
        random_col_i = torch.from_numpy(np.random.permutation(samples.size(-1))).long().to(samples.device)
        samples = samples[..., random_col_i]
        loss = torch.exp(dist.log_prob(samples[..., :1]))
        loss = torch.sum(loss * weight, dim=-1)  # (B)
        loss = loss.masked_select(num_samples > 0)
        loss = torch.mean(-torch.log(loss + 0.0001))
        return loss
