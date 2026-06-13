import torch
from torch import nn
import numpy as np
from einops import rearrange

from models.seq_model import get_batch_mask
from metrics.likelyhood import flat_categorical


class CategoricalKLLoss(nn.Module):
    def __init__(self, nsample_thres=0, select_step=None):
        super().__init__()
        self.name = f'CatKLLoss-t{nsample_thres}'
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))

        self.nsample_thres = nsample_thres
        self.kl = nn.KLDivLoss(reduction="none")

    def forward(self, categories, samples, num_samples, hists):
        categories, samples, num_samples, hists = flat_categorical(
            categories, samples, num_samples, hists, self.select_step)

        loss = self.kl(torch.log(categories + 1e-4), hists).sum(-1)
        loss = loss.masked_select(num_samples >= self.nsample_thres).mean()
        return loss