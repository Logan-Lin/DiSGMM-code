import torch
from torch import nn
import numpy as np
from einops import rearrange


class PortionMasker(nn.Module):
    def __init__(self, target_prop, random_seed=None):
        super().__init__()
        self.name = f'PortionMasker-t{target_prop}'
        self.target_prop = target_prop
        self.random_seed = random_seed

    def forward(self, samples, num_samples, hists):
        B, T, V = num_samples.shape
        valid_mask = rearrange(num_samples > 0, 'B T V -> (B T) V')  # (BT, V)
        full_row_i = torch.arange(V).long().to(samples.device)
        mask = []
        for valid_row_mask in valid_mask:
            mask_num = torch.floor(torch.clamp(valid_row_mask.long().sum() / V + self.target_prop - 1, min=0) * V).long()
            cand_mask_i = full_row_i.masked_select(valid_row_mask)
            row_mask_i = cand_mask_i[np.random.permutation(cand_mask_i.size(0)).astype(int)][:mask_num]
            row_mask = torch.isin(full_row_i, row_mask_i)
            mask.append(row_mask)
        mask = rearrange(torch.stack(mask, 0), '(B T) V -> B T V', B=B)

        samples = samples.masked_fill(mask.unsqueeze(-1), -1)
        num_samples = num_samples.masked_fill(mask, 0)
        hists = hists.masked_fill(mask.unsqueeze(-1), 0)
        return samples, num_samples, hists