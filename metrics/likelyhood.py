import torch
from torch import nn
from einops import rearrange, repeat

from models.seq_model import get_batch_mask


class MDN:
    def __init__(self, select_step=None):
        self.name = 'MDN'
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))

    def __call__(self, weight, mean, var, samples, num_samples):
        weight, mean, var, samples, num_samples = flat_gmm(weight, mean, var, samples, num_samples, self.select_step)

        dist = torch.distributions.Normal(loc=mean, scale=var)
        loss = torch.stack([torch.exp(dist.log_prob(samples[..., i:i+1]))
                            for i in range(samples.size(-1))], 1)  # (B, num_samples, num_model)
        loss = torch.sum(loss * weight.unsqueeze(1), dim=-1)  # (B, num_samples)

        mask = get_batch_mask(samples.size(0), samples.size(-1), num_samples.long())
        loss = loss.masked_select(~mask)
        return loss


class CategoricalMDN:
    def __init__(self, min_val, max_val, select_step=None):
        super().__init__()
        self.name = f'CatMDN'
        self.select_step = select_step
        if select_step is not None:
            self.name += '-' + ','.join(map(str, select_step))
        
        self.min_val = min_val
        self.max_val = max_val
        # self.var_scale = var_scale
        # self.mdn = MDN(select_step=select_step)
        
    def __call__(self, categories, samples, num_samples):
        categories, samples, num_samples, _ = flat_categorical(categories, samples, num_samples, categories, self.select_step)
        nbins = categories.size(-1)
        sample_bins = (samples - self.min_val) / (self.max_val - self.min_val) * nbins
        sample_bins = torch.clamp(sample_bins.long(), min=0, max=nbins-1)
        dist = torch.distributions.Categorical(categories)
        loss = torch.stack([torch.exp(dist.log_prob(sample_bins[..., i])) / (self.max_val - self.min_val) * nbins
                            for i in range(sample_bins.size(-1))], 1)  # (B, num_samples)
        mask = get_batch_mask(samples.size(0), samples.size(-1), num_samples.long())
        loss = loss.masked_select(~mask)
        return loss

        # B, T, V, nbins = categories.shape
        # weight = categories
        # mean = torch.linspace(self.min_val, self.max_val, nbins+1, device=categories.device)
        # mean = repeat((mean[:-1] + mean[1:]) / 2, 'nbins -> B T V nbins', B=B, T=T, V=V)
        # var = (self.max_val - self.min_val) / nbins / self.var_scale
        # var = repeat(torch.tensor([var], device=categories.device), '1 -> B T V nbins', B=B, T=T, V=V, nbins=nbins)

        # return self.mdn(weight, mean, var, samples, num_samples)


def flat_gmm(weight, mean, var, samples, num_samples, select_step=None):
    if select_step is not None:
        weight, mean, var, samples, num_samples = [item[:, select_step]
                                                   for item in [weight, mean, var, samples, num_samples]]
    weight, mean, var = [rearrange(item, 'B T V nmodel -> (B T V) nmodel') for item in [weight, mean, var]]
    samples = rearrange(samples, 'B T V nsample -> (B T V) nsample')
    num_samples = rearrange(num_samples, 'B T V -> (B T V)')
    return weight, mean, var, samples, num_samples


def flat_categorical(categories, samples, num_samples, hists, select_step=None):
    if select_step is not None:
        categories, samples, num_samples, hists = [item[:, select_step] 
                                                   for item in [categories, samples, num_samples, hists]]
    categories = rearrange(categories, 'B T V nbins -> (B T V) nbins')
    samples = rearrange(samples, 'B T V nsample -> (B T V) nsample')
    num_samples = rearrange(num_samples, 'B T V -> (B T V)')
    hists = rearrange(hists, 'B T V nbins -> (B T V) nbins')
    return categories, samples, num_samples, hists